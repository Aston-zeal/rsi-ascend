"""In-process hot-swap control service (offline, no device)."""

import json
import sys
import types
import urllib.error
import urllib.request

import pytest

from rsi_ascend.hotswap import (
    HotSwapError,
    HotSwapService,
    PolicyApplier,
    serve,
    serve_from_env,
)


def make_module(name: str, source: str) -> types.ModuleType:
    module = types.ModuleType(name)
    exec(compile(source, name, "exec"), module.__dict__)  # noqa: S102 - test fixture source
    sys.modules[name] = module
    return module


@pytest.fixture
def engine():
    module = make_module("rsi_test_engine", "def scale(x):\n    return x * 2\n")
    alias = make_module("rsi_test_alias", "from rsi_test_engine import scale\n")
    state = {"policy": 8, "invalidated": [], "rebuilt": 0, "quiesced": 0, "resumed": 0,
             "weights": None, "restored": []}

    def apply_policy(value):
        previous, state["policy"] = state["policy"], value
        return previous

    def restore_policy(previous):
        state["restored"].append(previous)
        state["policy"] = previous

    service = HotSwapService(
        token="secret",
        policy=[PolicyApplier("serve_args.max-num-seqs", apply_policy, restore_policy)],
        code_modules=["rsi_test_engine"],
        invalidate=lambda modules: state["invalidated"].extend(modules),
        rebuild_graphs=lambda: state.__setitem__("rebuilt", state["rebuilt"] + 1),
        refresh_weights=lambda request: {"loaded": request["path"]},
        restore_weights=lambda receipt: state.__setitem__("weights", receipt),
        quiesce=lambda: state.__setitem__("quiesced", state["quiesced"] + 1),
        resume=lambda: state.__setitem__("resumed", state["resumed"] + 1),
        identity={"engine": "fake"},
    )
    yield service, state, module, alias
    sys.modules.pop("rsi_test_engine", None)
    sys.modules.pop("rsi_test_alias", None)


def test_describe_reports_registered_capabilities(engine):
    service, _, _, _ = engine
    described = service.describe()
    assert described["protocol"] == 1
    assert described["policy_keys"] == ["serve_args.max-num-seqs"]
    assert described["code_modules"] == ["rsi_test_engine"]
    assert described["weights"] is True and described["graph_rebuild"] is True
    assert described["isolated"] is False and described["identity"] == {"engine": "fake"}


def test_policy_apply_and_rollback(engine):
    service, state, _, _ = engine
    receipt = service.apply({"tier": "tier-1", "policy": {"serve_args.max-num-seqs": 16}})
    assert receipt["generation"] == 1 and receipt["tier"] == "tier-1"
    assert state["policy"] == 16
    assert service.verify()["current"]["policy_keys"] == ["serve_args.max-num-seqs"]
    rolled = service.rollback()
    assert rolled["rolled_back"] is True and state["policy"] == 8
    assert service.rollback()["rolled_back"] is False


def test_unknown_policy_key_is_refused_without_changing_state(engine):
    service, state, _, _ = engine
    with pytest.raises(HotSwapError, match="not registered"):
        service.apply({"tier": "tier-1", "policy": {"serve_args.max-model-len": 4096}})
    assert state["policy"] == 8 and service.verify()["generation"] == 0


def test_failed_policy_applier_restores_the_earlier_keys():
    applied = []

    def first(value):
        applied.append(("first", value))
        return "old-first"

    def second(value):
        raise RuntimeError("engine refused the value")

    service = HotSwapService(
        token="secret",
        policy=[
            PolicyApplier("a", first, lambda previous: applied.append(("restore-a", previous))),
            PolicyApplier("b", second, lambda previous: applied.append(("restore-b", previous))),
        ],
    )
    with pytest.raises(HotSwapError, match="policy key 'b' failed"):
        service.apply({"tier": "tier-1", "policy": {"a": 1, "b": 2}})
    assert applied == [("first", 1), ("restore-a", "old-first")]


def test_code_replacement_needs_a_quiesced_service(engine):
    service, state, _, _ = engine
    with pytest.raises(HotSwapError, match="quiesced"):
        service.apply({"tier": "tier-2", "patches": [
            {"module": "rsi_test_engine", "source": "def scale(x):\n    return x * 3\n"}]})
    assert state["quiesced"] == 0


def test_code_replacement_rebinds_aliases_and_rolls_back(engine):
    service, state, module, alias = engine
    service.quiesce()
    receipt = service.apply({"tier": "tier-2", "patches": [
        {"module": "rsi_test_engine", "source": "def scale(x):\n    return x * 3\n"}],
        "rebuild_graphs": True})
    service.resume()
    assert receipt["functions"] == ["rsi_test_engine.scale", "rsi_test_alias.scale"]
    assert module.scale(2) == 6 and alias.scale(2) == 6
    assert state["invalidated"] == ["rsi_test_engine"] and state["rebuilt"] == 1
    assert state["quiesced"] == 1 and state["resumed"] == 1
    assert service.rollback()["rolled_back"] is True
    assert module.scale(2) == 4 and alias.scale(2) == 4


@pytest.mark.parametrize(("source", "message"), [
    ("def scale(x, y):\n    return x\n", "signature"),
    ("@staticmethod\ndef scale(x):\n    return x\n", "decorated"),
    ("import definitely_not_loaded_xyz\ndef scale(x):\n    return x\n", "cold import"),
    ("VALUE = 1\ndef scale(x):\n    return x\n", "only functions"),
    ("def other(x):\n    return x\n", "not a module-level function"),
    ("def scale(x):\n    return x\n", None),
])
def test_code_replacement_refuses_unsafe_patches(engine, source, message):
    service, _, module, _ = engine
    service.quiesce()
    request = {"tier": "tier-2", "patches": [{"module": "rsi_test_engine", "source": source}]}
    if message is None:
        request["patches"][0]["targets"] = ["absent"]
        message = "does not define absent"
    with pytest.raises(HotSwapError, match=message):
        service.apply(request)
    assert module.scale(2) == 4
    assert service.verify()["generation"] == 0


def test_a_module_docstring_is_allowed_in_a_patch(engine):
    service, _, module, alias = engine
    service.quiesce()
    receipt = service.apply({"tier": "tier-2", "patches": [{
        "module": "rsi_test_engine",
        "source": '"""Replaced by the coordinator."""\n\ndef scale(x):\n    return x * 7\n',
    }]})
    service.resume()
    assert receipt["functions"] == ["rsi_test_engine.scale", "rsi_test_alias.scale"]
    assert module.scale(2) == 14 and alias.scale(2) == 14


def test_unregistered_module_and_missing_graph_hook_are_refused(engine):
    service, _, _, _ = engine
    service.quiesce()
    with pytest.raises(HotSwapError, match="not registered"):
        service.apply({"tier": "tier-2", "patches": [{"module": "rsi_test_alias", "source": "def scale(x):\n    return x\n"}]})
    unregistered = HotSwapService(token="secret", code_modules=["absent_module"])
    unregistered.quiesce()
    with pytest.raises(HotSwapError, match="not imported"):
        unregistered.apply({"tier": "tier-2", "patches": [
            {"module": "absent_module", "source": "def f():\n    return 1\n"}]})
    plain = HotSwapService(token="secret", code_modules=["rsi_test_engine"])
    plain.quiesce()
    with pytest.raises(HotSwapError, match="graph rebuild hook"):
        plain.apply({"tier": "tier-2", "rebuild_graphs": True, "patches": [
            {"module": "rsi_test_engine", "source": "def scale(x):\n    return x * 3\n"}]})


def test_weights_tier_requires_a_reversible_refresher(engine):
    service, state, _, _ = engine
    with pytest.raises(HotSwapError, match="quiesced"):
        service.apply({"tier": "tier-3", "request": {"path": "/weights"}})
    service.quiesce()
    receipt = service.apply({"tier": "tier-3", "request": {"path": "/weights"}})
    assert receipt["weights"]["receipt"] == {"loaded": "/weights"}
    assert service.rollback()["rolled_back"] is True
    assert state["weights"]["request"] == {"path": "/weights"}
    without = HotSwapService(token="secret", refresh_weights=lambda request: {})
    without.quiesce()
    with pytest.raises(HotSwapError, match="reversible weights refresher"):
        without.apply({"tier": "tier-3", "request": {"path": "/weights"}})


def test_unverifiable_rollback_isolates_the_service():
    def apply_policy(value):
        return "previous"

    def restore_policy(previous):
        raise RuntimeError("engine cannot restore")

    service = HotSwapService(token="secret", policy=[PolicyApplier("k", apply_policy, restore_policy)])
    service.apply({"tier": "tier-1", "policy": {"k": 1}})
    result = service.rollback()
    assert result["rolled_back"] is False and result["isolated"] is True
    assert service.describe()["isolated"] is True
    with pytest.raises(HotSwapError, match="isolated"):
        service.apply({"tier": "tier-1", "policy": {"k": 2}})


def test_handle_checks_the_token_and_the_action(engine):
    service, _, _, _ = engine
    assert service.handle({"token": "wrong", "action": "describe"}) == {
        "ok": False, "error": "unauthorized"}
    assert service.handle({"action": "describe"})["error"] == "unauthorized"
    assert service.handle("not an object")["ok"] is False
    assert service.handle({"token": "secret", "action": "nonsense"})["error"].startswith("unknown action")
    described = service.handle({"token": "secret", "action": "describe"})
    assert described["ok"] is True and described["result"]["pid"] > 0
    refused = service.handle({"token": "secret", "action": "apply", "tier": "tier-9"})
    assert refused["ok"] is False and "unknown tier" in refused["error"]


def test_serve_publishes_a_loopback_endpoint_without_the_token(tmp_path, engine):
    service, state, _, _ = engine
    endpoint = tmp_path / "endpoint.json"
    server = serve(service, endpoint_file=endpoint)
    try:
        published = json.loads(endpoint.read_text(encoding="utf-8"))
        assert published["url"].startswith("http://127.0.0.1:")
        assert "secret" not in endpoint.read_text(encoding="utf-8")
        assert published["token_sha256"] != "secret"

        def post(payload):
            request = urllib.request.Request(
                server.url, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    return response.status, json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8"))

        status, body = post({"token": "secret", "action": "apply", "tier": "tier-1",
                             "policy": {"serve_args.max-num-seqs": 32}})
        assert status == 200 and body["ok"] is True and state["policy"] == 32
        status, body = post({"token": "bad", "action": "describe"})
        assert status == 409 and body["ok"] is False
        status, body = post({"token": "secret", "action": "verify"})
        assert body["result"]["generation"] == 1
    finally:
        server.stop()
    assert not endpoint.exists()


def test_serve_from_env_starts_only_with_a_token(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_HOTSWAP_TOKEN", raising=False)
    assert serve_from_env() is None
    endpoint = tmp_path / "env-endpoint.json"
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    monkeypatch.setenv("RSI_HOTSWAP_MODULES", "rsi_test_engine, rsi_test_alias")
    monkeypatch.setenv("RSI_HOTSWAP_ENDPOINT_FILE", str(endpoint))
    server = serve_from_env()
    try:
        assert server is not None
        assert server.service.describe()["code_modules"] == ["rsi_test_engine", "rsi_test_alias"]
        assert endpoint.is_file()
    finally:
        server.stop()
    with pytest.raises(HotSwapError):
        HotSwapService(token="")
