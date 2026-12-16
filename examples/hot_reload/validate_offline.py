"""Isolated validation of the tiered hot-update path against a real served process.

Starts ``examples/hot_reload/fake_engine.py`` as a separate process, drives the
harness session against it and checks capability discovery, a tier-1 policy
activation with verification, an explicit rollback, a refused multi-key
activation that rolls back the keys it already applied, a tier-2 code
replacement with quiesce and graph rebuild, and the cold-start fallbacks.

It prints one JSON report and exits non-zero when a check fails. No NPU, model
or agent CLI is involved: this validates the wiring, not device behaviour.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOKEN = "offline-validation-token"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def http(url, payload=None, *, token=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Admin-Token"] = token
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8") or "{}")


def config(max_num_seqs=8, *, eager=False, env=None, pythonpath=None):
    serve_args = {"max-num-seqs": max_num_seqs}
    if eager:
        serve_args["enforce-eager"] = True
    environment = dict(env or {})
    if pythonpath:
        environment["PYTHONPATH"] = pythonpath
    return {"serve_args": serve_args, "additional_config": {}, "env": environment}


def main() -> int:
    from rsi_ascend.config import Config
    from rsi_ascend.executor import LocalExecutor
    from rsi_ascend.hot_reload import HotReloadError, HotReloadSession

    work = Path(tempfile.mkdtemp(prefix="rsi-hot-reload-"))
    endpoint = work / "hotswap.json"
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "RSI_HOTSWAP_TOKEN": TOKEN,
        "RSI_HOTSWAP_CAPABILITIES": str(REPO / "examples/hot_reload/capabilities.json"),
        "RSI_HOTSWAP_ENDPOINT_FILE": str(endpoint),
    }
    # The coordinator reads the token from its own environment, exactly as a real session does.
    os.environ["RSI_HOTSWAP_TOKEN"] = TOKEN
    log = (work / "engine.log").open("w", encoding="utf-8")
    engine = subprocess.Popen(
        [sys.executable, str(REPO / "examples/hot_reload/fake_engine.py"), "fake-model",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    checks: list[dict] = []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    def state():
        return http(f"{base}/admin/state", token=TOKEN)[1]

    def scaled():
        status, body = http(f"{base}/v1/chat/completions", {
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
        })
        if status != 200:
            return f"HTTP {status}"
        return body["choices"][0]["message"]["content"]

    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if http(f"{base}/health")[0] == 200:
                    break
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        else:
            raise SystemExit("the fake engine never became healthy")

        cfg = Config({
            "model": {"path": "fake-model"},
            "session": {"work_dir": str(work)},
            "hot_reload": {
                "enabled": True,
                "endpoint_file": str(endpoint),
                "token_env": "RSI_HOTSWAP_TOKEN",
                "modules": ["fake_engine_ops"],
                "rebuild_graphs": True,
                "timeout_s": 60,
            },
        })
        session = HotReloadSession(cfg, LocalExecutor())

        described = session.describe()
        check("capabilities", described["policy_keys"] == [
            "serve_args.enforce-eager", "serve_args.max-num-seqs"]
            and described["code_modules"] == ["fake_engine_ops"]
            and described["weights"] is True and described["graph_rebuild"] is True,
            {key: described[key] for key in ("policy_keys", "code_modules", "weights", "graph_rebuild")})

        plan = session.plan(config(8), config(16))
        activation = session.apply(plan)
        check("tier-1 activation", plan.kind == "tier-1" and activation.tier == "tier-1"
              and activation.generation == 1 and state()["policy"]["serve_args.max-num-seqs"] == 16,
              {"plan": plan.as_dict(), "seconds": round(activation.seconds, 3),
               "policy": state()["policy"]})

        rolled = session.rollback()
        check("explicit rollback", rolled["rolled_back"] is True
              and state()["policy"]["serve_args.max-num-seqs"] == 8,
              {"rollback": rolled, "policy": state()["policy"]})

        refused_plan = session.plan(config(8), config(32, eager=True))
        before = session.verify()["generation"]
        try:
            session.apply(refused_plan)
            refused = None
        except HotReloadError as exc:
            refused = str(exc)
        policy = state()["policy"]
        check("refused activation rolls back applied keys",
              refused is not None and "enforce-eager" in refused
              and policy["serve_args.max-num-seqs"] == 8
              and "serve_args.enforce-eager" not in policy
              and session.verify()["generation"] == before and session.isolated is False,
              {"error": refused, "policy": policy, "generation": session.verify()["generation"]})

        resident = work / "resident"
        candidate = work / "candidate"
        resident.mkdir()
        candidate.mkdir()
        (resident / "fake_engine_ops.py").write_text("def scale(value):\n    return value * 2\n", encoding="utf-8")
        (candidate / "fake_engine_ops.py").write_text("def scale(value):\n    return value * 5\n", encoding="utf-8")
        code_plan = session.plan(config(8, pythonpath=str(resident)),
                                 config(8, pythonpath=str(candidate)),
                                 resident_root=str(resident), candidate_root=str(candidate))
        before_content = scaled()
        code_activation = session.apply(code_plan)
        after_content = scaled()
        events = [row["event"] for row in state()["events"]]
        check("tier-2 code replacement", code_plan.kind == "tier-2"
              and code_activation.tier == "tier-2"
              and before_content.startswith("scaled=10") and after_content.startswith("scaled=25")
              and {"quiesce", "resume", "invalidate", "rebuild_graphs"} <= set(events),
              {"before": before_content, "after": after_content, "events": events[-6:]})

        code_rollback = session.rollback()
        check("tier-2 rollback", code_rollback["rolled_back"] is True
              and scaled().startswith("scaled=10"),
              {"rollback": code_rollback, "after": scaled()})

        cold_env = session.plan(config(8), config(8, env={"TASK_QUEUE_ENABLE": "2"}))
        unregistered = {"serve_args": {"max-num-seqs": 8, "max-model-len": 4096},
                        "additional_config": {}, "env": {}}
        cold_key = session.plan(config(8), unregistered)
        reuse = session.plan(config(8), config(8))
        check("cold-start fallbacks", cold_env.kind == "cold" and cold_key.kind == "cold"
              and "not hot-applicable" in cold_key.reason
              and reuse.kind == "reuse",
              {"env": cold_env.as_dict(), "unknown_key": cold_key.as_dict(), "same": reuse.as_dict()})

        weights_plan = session.plan(config(8), config(8))
        check("service still usable", weights_plan.kind == "reuse" and session.isolated is False,
              {"isolated": session.isolated, "generation": session.verify()["generation"]})
    finally:
        engine.terminate()
        try:
            engine.wait(timeout=10)
        except subprocess.TimeoutExpired:
            engine.kill()
        log.close()

    report = {"ok": all(item["ok"] for item in checks), "checks": checks,
              "engine_log": str(work / "engine.log")}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
