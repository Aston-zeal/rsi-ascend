"""Harness side of the hot-update protocol against a real in-process service."""

import sys
import types

import pytest

from rsi_ascend.config import Config
from rsi_ascend.executor import LocalExecutor
from rsi_ascend.hot_reload import ChangePlan, HotReloadError, HotReloadSession
from rsi_ascend.hotswap import HotSwapService, PolicyApplier, serve


def make_module(name: str, source: str) -> types.ModuleType:
    module = types.ModuleType(name)
    exec(compile(source, name, "exec"), module.__dict__)  # noqa: S102 - test fixture source
    sys.modules[name] = module
    return module


def config(**overrides):
    value = {"serve_args": {"max-num-seqs": 8}, "additional_config": {}, "env": {}}
    value.update(overrides)
    return value


@pytest.fixture
def session(tmp_path, monkeypatch):
    module = make_module("rsi_test_engine", "def scale(x):\n    return x * 2\n")
    state = {"policy": 8, "quiesced": 0, "resumed": 0, "rebuilt": 0}

    def apply_policy(value):
        previous, state["policy"] = state["policy"], value
        return previous

    service = HotSwapService(
        token="secret",
        policy=[PolicyApplier("serve_args.max-num-seqs", apply_policy,
                              lambda previous: state.__setitem__("policy", previous))],
        code_modules=["rsi_test_engine"],
        invalidate=lambda modules: None,
        rebuild_graphs=lambda: state.__setitem__("rebuilt", state["rebuilt"] + 1),
        quiesce=lambda: state.__setitem__("quiesced", state["quiesced"] + 1),
        resume=lambda: state.__setitem__("resumed", state["resumed"] + 1),
        identity={"engine": "fake"},
    )
    endpoint = tmp_path / "endpoint.json"
    server = serve(service, endpoint_file=endpoint)
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    cfg = Config({
        "model": {"path": "m"},
        "session": {"work_dir": str(tmp_path)},
        "hot_reload": {
            "enabled": True,
            "endpoint_file": str(endpoint),
            "modules": ["rsi_test_engine"],
            "rebuild_graphs": True,
        },
    })
    yield HotReloadSession(cfg, LocalExecutor()), service, module, state, tmp_path
    server.stop()
    sys.modules.pop("rsi_test_engine", None)


def worktree(root, source, *, extra=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "rsi_test_engine.py").write_text(source, encoding="utf-8")
    if extra:
        (root / extra).parent.mkdir(parents=True, exist_ok=True)
        (root / extra).write_text("VALUE = 1\n", encoding="utf-8")
    return str(root)


def test_plan_reuses_an_identical_configuration(session):
    hot, _, _, _, _ = session
    assert hot.plan(config(), config()).kind == "reuse"


def test_plan_uses_tier1_for_a_registered_key(session):
    hot, _, _, _, _ = session
    plan = hot.plan(config(), config(serve_args={"max-num-seqs": 16}))
    assert plan.kind == "tier-1"
    assert plan.payload == {"policy": {"serve_args.max-num-seqs": 16}}


@pytest.mark.parametrize(("requested", "reason"), [
    (config(serve_args={"max-model-len": 4096}), "not hot-applicable"),
    (config(env={"TASK_QUEUE_ENABLE": "2"}), "environment variables"),
    (config(serve_args={}), "removed key"),
])
def test_plan_falls_back_to_a_cold_start(session, requested, reason):
    hot, _, _, _, _ = session
    plan = hot.plan(config(), requested)
    assert plan.kind == "cold" and reason in plan.reason


def test_plan_is_cold_without_a_resident_service(session):
    hot, _, _, _, _ = session
    assert hot.plan(None, config()).kind == "cold"


def test_apply_tier1_measures_verifies_and_rolls_back(session):
    hot, _, _, state, _ = session
    activation = hot.apply(hot.plan(config(), config(serve_args={"max-num-seqs": 16})))
    assert activation.tier == "tier-1" and activation.generation == 1
    assert activation.seconds >= 0 and activation.isolated is False
    assert state["policy"] == 16
    assert hot.verify()["generation"] == 1
    assert hot.rollback()["rolled_back"] is True and state["policy"] == 8


def test_apply_reuse_reports_the_current_generation(session):
    hot, _, _, _, _ = session
    activation = hot.apply(ChangePlan("reuse"))
    assert activation.tier == "reuse" and activation.generation == 0


def test_apply_rejects_a_cold_plan(session):
    hot, _, _, _, _ = session
    with pytest.raises(HotReloadError, match="cannot apply"):
        hot.apply(ChangePlan("cold"))


def test_tier2_replaces_code_from_the_candidate_worktree(session):
    hot, _, module, state, tmp_path = session
    resident = worktree(tmp_path / "resident", "def scale(x):\n    return x * 2\n")
    candidate = worktree(tmp_path / "candidate", "def scale(x):\n    return x * 5\n")
    current = config(env={"PYTHONPATH": resident})
    requested = config(env={"PYTHONPATH": candidate})
    plan = hot.plan(current, requested, resident_root=resident, candidate_root=candidate)
    assert plan.kind == "tier-2"
    assert plan.payload["patches"][0]["module"] == "rsi_test_engine"
    assert plan.payload["rebuild_graphs"] is True
    activation = hot.apply(plan)
    assert activation.tier == "tier-2"
    assert module.scale(2) == 10
    assert state["quiesced"] == 1 and state["resumed"] == 1 and state["rebuilt"] == 1
    assert hot.rollback()["rolled_back"] is True and module.scale(2) == 4


@pytest.mark.parametrize("case", ["outside", "missing", "no-modules", "no-roots"])
def test_tier2_falls_back_to_a_cold_start(session, case, tmp_path):
    hot, _, _, _, _ = session
    resident = worktree(tmp_path / "resident", "def scale(x):\n    return x * 2\n")
    candidate = worktree(tmp_path / "candidate", "def scale(x):\n    return x * 5\n")
    current = config(env={"PYTHONPATH": resident})
    requested = config(env={"PYTHONPATH": candidate})
    if case == "outside":
        (tmp_path / "candidate" / "other.py").write_text("VALUE = 2\n", encoding="utf-8")
        (tmp_path / "resident" / "other.py").write_text("VALUE = 1\n", encoding="utf-8")
    elif case == "missing":
        (tmp_path / "candidate" / "rsi_test_engine.py").unlink()
    elif case == "no-modules":
        hot.cfg = Config({
            "model": {"path": "m"},
            "session": {"work_dir": str(tmp_path)},
            "hot_reload": {
                "enabled": True,
                "endpoint_file": str(tmp_path / "endpoint.json"),
                "modules": [],
            },
        })
    roots = {} if case == "no-roots" else {"resident_root": resident, "candidate_root": candidate}
    plan = hot.plan(current, requested, **roots)
    assert plan.kind == "cold" and plan.reason


def test_a_refused_apply_leaves_the_service_usable(session):
    hot, _, module, _, tmp_path = session
    resident = worktree(tmp_path / "resident", "def scale(x):\n    return x * 2\n")
    candidate = worktree(tmp_path / "candidate", "def scale(x, y):\n    return x * y\n")
    plan = hot.plan(config(env={"PYTHONPATH": resident}), config(env={"PYTHONPATH": candidate}),
                    resident_root=resident, candidate_root=candidate)
    with pytest.raises(HotReloadError, match="signature"):
        hot.apply(plan)
    assert module.scale(2) == 4
    assert hot.isolated is False
    assert hot.verify()["generation"] == 0


def test_an_isolated_service_plans_a_cold_start(tmp_path, monkeypatch):
    def restore(previous):
        raise RuntimeError("engine cannot restore")

    service = HotSwapService(
        token="secret",
        policy=[PolicyApplier("serve_args.max-num-seqs", lambda value: "previous", restore)],
    )
    endpoint = tmp_path / "endpoint.json"
    server = serve(service, endpoint_file=endpoint)
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    cfg = Config({
        "model": {"path": "m"},
        "session": {"work_dir": str(tmp_path)},
        "hot_reload": {"enabled": True, "endpoint_file": str(endpoint)},
    })
    hot = HotReloadSession(cfg, LocalExecutor())
    try:
        hot.apply(hot.plan(config(), config(serve_args={"max-num-seqs": 16})))
        assert hot.rollback()["isolated"] is True
        assert hot.isolated is True
        assert hot.plan(config(), config(serve_args={"max-num-seqs": 32})).kind == "cold"
    finally:
        server.stop()


def test_missing_endpoint_or_token_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    without_endpoint = Config({"model": {"path": "m"}, "session": {"work_dir": str(tmp_path)}})
    with pytest.raises(HotReloadError, match="endpoint_file"):
        HotReloadSession(without_endpoint, LocalExecutor()).describe()
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text('{"url": "http://127.0.0.1:1/control"}', encoding="utf-8")
    cfg = Config({
        "model": {"path": "m"},
        "session": {"work_dir": str(tmp_path)},
        "hot_reload": {"enabled": True, "endpoint_file": str(endpoint)},
    })
    monkeypatch.delenv("RSI_HOTSWAP_TOKEN", raising=False)
    with pytest.raises(HotReloadError, match="RSI_HOTSWAP_TOKEN"):
        HotReloadSession(cfg, LocalExecutor()).describe()
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    endpoint.write_text('{"url": "https://example.invalid/control"}', encoding="utf-8")
    with pytest.raises(HotReloadError, match="loopback"):
        HotReloadSession(cfg, LocalExecutor()).describe()
