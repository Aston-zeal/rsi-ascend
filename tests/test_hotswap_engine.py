"""Command-driven engine bootstrap for the hot-swap control service (offline)."""

import json
import sys

import pytest

from rsi_ascend.hotswap import HotSwapError
from rsi_ascend.hotswap_engine import (
    CAPABILITIES_ENV,
    CapabilityError,
    HookError,
    build_service,
    load_capabilities,
    serve_from_env,
)

HOOK = """
import json, os, sys
payload = json.loads(sys.stdin.read() or "{}")
state_path = os.environ["HOOK_STATE"]
state = json.load(open(state_path)) if os.path.exists(state_path) else {}
action = sys.argv[1]
if action == "apply" and payload.get("key") == "serve_args.refused":
    sys.stderr.write("engine refuses the key\\n")
    raise SystemExit(1)
if action == "apply":
    previous = state.get(payload["key"])
    state[payload["key"]] = payload["value"]
    json.dump(state, open(state_path, "w"))
    print(json.dumps({"previous": previous}))
elif action == "restore":
    state[payload["key"]] = payload["value"]
    json.dump(state, open(state_path, "w"))
    print(json.dumps({"restored": True}))
elif action == "weights":
    state["weights"] = payload.get("revision", "refreshed")
    json.dump(state, open(state_path, "w"))
    print(json.dumps({"loaded": state["weights"], "previous": {"revision": "base"}}))
elif action == "restore-weights":
    state["weights"] = (payload.get("receipt") or {}).get("previous", {}).get("revision", "base")
    json.dump(state, open(state_path, "w"))
    print(json.dumps({"restored": True}))
else:
    state.setdefault("calls", []).append(action)
    json.dump(state, open(state_path, "w"))
    print(json.dumps({"ok": True, "action": action, "payload": payload}))
"""


def capabilities(tmp_path, **overrides):
    document = {
        "timeout_s": 30,
        "identity": {"engine": "fake"},
        "policy": [
            {
                "key": "serve_args.max-num-seqs",
                "apply_command": ["{python}", "hook.py", "apply"],
                "restore_command": ["{python}", "hook.py", "restore"],
            },
            {
                "key": "serve_args.refused",
                "apply_command": ["{python}", "hook.py", "apply"],
                "restore_command": ["{python}", "hook.py", "restore"],
            },
        ],
        "code_modules": ["pkg.mod"],
        "invalidate_command": ["{python}", "hook.py", "invalidate"],
        "rebuild_graphs_command": ["{python}", "hook.py", "rebuild-graphs"],
        "quiesce_command": ["{python}", "hook.py", "quiesce"],
        "resume_command": ["{python}", "hook.py", "resume"],
        "refresh_weights_command": ["{python}", "hook.py", "weights"],
        "restore_weights_command": ["{python}", "hook.py", "restore-weights"],
    }
    document.update(overrides)
    path = tmp_path / "capabilities.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "hook.py").write_text(HOOK, encoding="utf-8")
    return path


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOK_STATE", str(tmp_path / "state.json"))
    path = capabilities(tmp_path)
    return build_service("secret", load_capabilities(path)), tmp_path / "state.json"


def read_state(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_load_capabilities_validates_the_document(tmp_path):
    loaded = load_capabilities(capabilities(tmp_path))
    assert loaded["code_modules"] == ["pkg.mod"]
    assert [entry["key"] for entry in loaded["policy"]] == ["serve_args.max-num-seqs", "serve_args.refused"]
    assert set(loaded["commands"]) == {
        "invalidate_command", "rebuild_graphs_command", "quiesce_command", "resume_command",
        "refresh_weights_command", "restore_weights_command",
    }


@pytest.mark.parametrize("overrides", [
    {"policy": [{"key": "k", "apply_command": [], "restore_command": ["x"]}]},
    {"policy": [{"key": "k", "apply_command": ["x"]}]},
    {"policy": [{"key": "k", "apply_command": ["x"], "restore_command": ["y"]},
                {"key": "k", "apply_command": ["x"], "restore_command": ["y"]}]},
    {"code_modules": [""]},
    {"timeout_s": 0},
    {"timeout_s": True},
    {"invalidate_command": "python hook.py"},
    {"restore_weights_command": None},
    {"identity": []},
])
def test_invalid_capability_documents_are_rejected(tmp_path, overrides):
    with pytest.raises(CapabilityError):
        load_capabilities(capabilities(tmp_path, **overrides))


def test_unreadable_capability_document_is_reported(tmp_path):
    with pytest.raises(CapabilityError):
        load_capabilities(tmp_path / "absent.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(CapabilityError):
        load_capabilities(broken)


def test_command_hooks_apply_and_roll_back_policy(service):
    built, state_path = service
    receipt = built.apply({"tier": "tier-1", "policy": {"serve_args.max-num-seqs": 16}})
    assert receipt["generation"] == 1
    assert read_state(state_path)["serve_args.max-num-seqs"] == 16
    assert built.rollback()["rolled_back"] is True
    assert read_state(state_path)["serve_args.max-num-seqs"] is None


def test_a_failing_hook_rolls_back_the_keys_it_already_applied(service):
    built, state_path = service
    with pytest.raises(HotSwapError, match="engine refuses the key"):
        built.apply({"tier": "tier-1", "policy": {
            "serve_args.max-num-seqs": 32, "serve_args.refused": True}})
    assert read_state(state_path).get("serve_args.max-num-seqs") is None
    assert built.verify()["generation"] == 0


def test_quiesce_resume_invalidate_and_graphs_run_their_commands(service):
    built, state_path = service
    assert built.describe()["graph_rebuild"] is True
    built.quiesce()
    built.resume()
    state = read_state(state_path)
    assert "quiesce" in state.get("calls", []) and "resume" in state.get("calls", [])


def test_weights_hooks_are_registered_together_and_reversible(service):
    built, state_path = service
    built.quiesce()
    receipt = built.apply({"tier": "tier-3", "request": {"revision": "v2"}})
    assert receipt["weights"]["receipt"]["loaded"] == "v2"
    assert read_state(state_path)["weights"] == "v2"
    built.rollback()
    assert read_state(state_path)["weights"] == "base"


def test_serve_from_env_uses_the_capability_document(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOK_STATE", str(tmp_path / "state.json"))
    path = capabilities(tmp_path)
    endpoint = tmp_path / "endpoint.json"
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    monkeypatch.setenv(CAPABILITIES_ENV, str(path))
    monkeypatch.setenv("RSI_HOTSWAP_ENDPOINT_FILE", str(endpoint))
    server = serve_from_env()
    try:
        described = server.service.describe()
        assert described["policy_keys"] == ["serve_args.max-num-seqs", "serve_args.refused"]
        assert described["code_modules"] == ["pkg.mod"]
        assert described["weights"] is True
        assert endpoint.is_file()
    finally:
        server.stop()


def test_serve_from_env_without_capabilities_registers_only_modules(tmp_path, monkeypatch):
    monkeypatch.delenv(CAPABILITIES_ENV, raising=False)
    monkeypatch.setenv("RSI_HOTSWAP_TOKEN", "secret")
    monkeypatch.setenv("RSI_HOTSWAP_MODULES", "pkg.mod, pkg.other")
    server = serve_from_env()
    try:
        described = server.service.describe()
        assert described["code_modules"] == ["pkg.mod", "pkg.other"]
        assert described["policy_keys"] == [] and described["weights"] is False
    finally:
        server.stop()


def test_hook_errors_are_reported_as_hook_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("HOOK_STATE", str(tmp_path / "state.json"))
    path = capabilities(tmp_path, policy=[{
        "key": "k",
        "apply_command": [sys.executable, "-c", "raise SystemExit(3)"],
        "restore_command": [sys.executable, "-c", "print('{}')"],
    }])
    built = build_service("secret", load_capabilities(path))
    with pytest.raises(HotSwapError, match="exited with 3"):
        built.apply({"tier": "tier-1", "policy": {"k": 1}})
    slow = capabilities(tmp_path, policy=[{
        "key": "k",
        "apply_command": [sys.executable, "-c", "import time; time.sleep(5)"],
        "restore_command": [sys.executable, "-c", "print('{}')"],
    }], timeout_s=0.5)
    with pytest.raises(HotSwapError, match="timed out"):
        build_service("secret", load_capabilities(slow)).apply({"tier": "tier-1", "policy": {"k": 1}})
