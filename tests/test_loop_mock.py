"""End-to-end offline run: every component is simulated, the coordinator logic is real."""

import json
import subprocess
from pathlib import Path

import pytest

from rsi_ascend.agents.mock import MockBackend
from rsi_ascend.config import Config
from rsi_ascend.loop import Coordinator
from rsi_ascend.recipe_kb import RecipeIdentity, RecipeKB
from rsi_ascend.state import KEEP, REVERT, STACK, StackStep
from rsi_ascend.util import fingerprint


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=rsi", "-c", "user.email=rsi@example.invalid", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    repo = tmp_path / "vllm-ascend"
    (repo / "vllm_ascend" / "ops").mkdir(parents=True)
    (repo / "vllm_ascend" / "ops" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "vllm_ascend" / "ops" / "layer.py").write_text("def layer(x):\n    return x\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    return repo


def make_cfg(tmp_path: Path, repo: Path | None, **override) -> Config:
    data = {
        "session": {"name": "mock-e2e", "work_dir": str(tmp_path / "run"), "budget_minutes": 60, "max_cycles": 2},
        "model": {"path": "Qwen/Qwen3-8B"},
        "framework": {"checkout": str(repo) if repo else None},
        "hardware": {"type": "mock-910b", "npus": 1},
        "probe": {"kind": "mock"},
        "server": {"kind": "mock"},
        "bench": {"kind": "mock"},
        "profile": {"kind": "mock", "enabled": True},
        "objective": {"accuracy": {"enabled": True, "kind": "mock"}},
        "agent": {"backend": "mock"},
        "cannbot": {"kernel_backend": "mock"},
        # Simulated rounds are instant; the default estimates assume real benchmarks.
        "measurement": {"round_cost_estimate_s": 1, "launch_cost_estimate_s": 1},
        "agent.turn_timeout_s": 5,
        "base": {"serve_args": {"max-model-len": 32768}, "env": {"TASK_QUEUE_ENABLE": "2"}},
    }
    for key, value in override.items():
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(data)


def turn(*intents) -> dict:
    return {"turn": json.dumps({"intents": list(intents)})}


def explore(name, args, **extra):
    return {"intent_type": "explore_config", "payload": {"name": name, "set_args": args, "reason": "test", **extra}}


def finish(reason="done"):
    return {"intent_type": "finish", "payload": {"reason": reason}}


def run_session(cfg: Config, script: list) -> Coordinator:
    backend = MockBackend(script)
    coordinator = Coordinator(cfg, backend=backend)
    coordinator.run()
    return coordinator


def score(cfg: Config, payload: dict) -> float:
    """The simulated throughput of a change on top of the stock configuration."""
    from rsi_ascend.bench import MockBenchRunner
    from rsi_ascend.stack import base_stack_config, with_change

    candidate, fp = with_change(base_stack_config(cfg), payload)
    return MockBenchRunner().run_round("score", stack_fingerprint=fp, out_dir=str(cfg.work_dir() / "scratch")).output_tps


def best_and_worst_batch(cfg: Config) -> tuple[int, int]:
    scores = sorted((score(cfg, {"set_args": {"max-num-seqs": n}}), n) for n in range(64, 2048, 64))
    return scores[-1][1], scores[0][1]


def test_incremental_worktrees_keep_the_previous_source_patch(tmp_path: Path, checkout: Path) -> None:
    cfg = make_cfg(tmp_path, checkout, **{"objective.incremental_improvement": True})
    coordinator = Coordinator(cfg, backend=MockBackend([]))
    coordinator._components()
    source = Path("vllm_ascend/ops/layer.py")
    first, _ = coordinator._create_task_worktree("first")
    patched = "def layer(x):\n    return x + 1\n"
    (first / source).write_text(patched, encoding="utf-8")
    coordinator.state.stack.append(StackStep("first", "source_patch", {"worktree": str(first)}, "fp", KEEP, 1.0))

    next_tree, _ = coordinator._create_task_worktree("second")
    assert (next_tree / source).read_text(encoding="utf-8") == patched
    (next_tree / source).write_text("def layer(x):\n    return x + 2\n", encoding="utf-8")
    coordinator._remove_task_worktree(next_tree)
    assert (first / source).read_text(encoding="utf-8") == patched


def test_full_offline_session_with_source_and_kernel_work(tmp_path: Path, checkout: Path, monkeypatch):
    monkeypatch.setenv("RSI_MOCK_KERNEL_FAIL", "")
    monkeypatch.delenv("RSI_MOCK_KERNEL_FAIL", raising=False)
    cfg = make_cfg(tmp_path, checkout)
    good, _bad = best_and_worst_batch(cfg)
    script = [
        turn({"intent_type": "remember", "payload": {"notes": ["larger batches help"]}}, explore("seqs", {"max-num-seqs": good})),
        turn({"intent_type": "patch_source", "payload": {"name": "fuse", "instruction": "Fuse add and norm.", "files_hint": ["vllm_ascend/ops/layer.py"]}}),
        {"task": {"text": "edited layer", "files": {"vllm_ascend/ops/layer.py": "def layer(x):\n    return x + 0\n"}}},
        turn(finish("framework done")),
        turn({"intent_type": "delegate_kernel", "payload": {"kernel": "aclnnFlashAttentionScore", "backend": "mock", "evidence": "45%"}}),
        turn(finish("second cycle")),
        turn(finish("no kernel left")),
    ]
    coordinator = run_session(cfg, script)
    state = coordinator.state

    assert state.phase == "CLOSE"
    assert state.stop_reason
    by_name = {a.name: a for a in state.attempts}
    assert by_name["seqs"].status == KEEP and by_name["seqs"].gain_pct > 1.0
    assert state.current_metric == pytest.approx(by_name["seqs"].candidate.median["output_tps"])
    assert by_name["fuse"].status in (KEEP, REVERT, STACK)
    assert by_name["kernel-aclnnFlashAttentionScore"].status in (KEEP, REVERT, STACK)
    # A kept source step leaves its worktree in place; a reverted one is removed.
    fuse_step = next((s for s in state.stack if s.name == "fuse"), None)
    worktrees = coordinator.work_dir / "worktrees"
    if fuse_step is None:
        assert not any(p.name.startswith("c1-002") for p in worktrees.iterdir())
    else:
        assert Path(fuse_step.change["worktree"]).is_dir()
    # Reports and logs exist, the knowledge base was written.
    assert (coordinator.work_dir / "report.md").is_file()
    assert (coordinator.work_dir / "summary.json").is_file()
    summary = json.loads((coordinator.work_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["kept_steps"] >= 1 and summary["total_gain_pct"] > 0
    events = [json.loads(line) for line in (coordinator.work_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "judged" for e in events) and any(e["event"] == "session_closed" for e in events)
    recipe = RecipeKB(coordinator.work_dir / "recipe_kb.sqlite3").get(RecipeIdentity(**state.identity))
    assert recipe is not None and recipe.sessions == 1 and recipe.best_metric == pytest.approx(state.current_metric)
    assert any(l.kind == "worked" for l in recipe.what_worked)
    assert any("larger batches" in l.text for l in recipe.remaining_gaps)


def test_denials_are_reported_to_the_planner_and_dry_levers_end_the_phase(tmp_path: Path):
    cfg = make_cfg(tmp_path, None)
    script = [
        turn(explore("eager", {"enforce-eager": True})),
        turn(explore("port", {"port": 9000})),
        turn({"intent_type": "patch_source", "payload": {"name": "p", "instruction": "x"}}),
        turn(explore("tok", {"max-num-batched-tokens": 8192})),
        turn(explore("gmu", {"gpu-memory-utilization": 0.95})),
        turn(explore("seqs", {"max-num-seqs": 336})),
        turn(finish()),
    ]
    coordinator = run_session(cfg, script)
    state = coordinator.state
    by_name = {a.name: a for a in state.attempts}
    assert by_name["port"].status == "DENIED" and by_name["port"].rule == "protected_field"
    assert by_name["p"].status == "DENIED" and by_name["p"].rule == "lever_unavailable"  # no framework checkout configured
    disabled = run_session(make_cfg(tmp_path / "disabled", None, **{"levers.source_patch": False}), [turn({"intent_type": "patch_source", "payload": {"name": "p2", "instruction": "x"}}), turn(finish()), turn(finish()), turn(finish())])
    assert disabled.state.attempts[0].rule == "lever_disabled"
    assert by_name["eager"].status == REVERT
    assert all(a.status != "KEEP" for a in state.attempts), "every candidate regressed or was denied"
    assert state.phase == "CLOSE"


def test_launch_failure_leads_to_enablement_then_recovery(tmp_path: Path, monkeypatch):
    cfg = make_cfg(tmp_path, None)
    from rsi_ascend.stack import base_stack_config

    stock = fingerprint(base_stack_config(cfg))
    monkeypatch.setenv("RSI_MOCK_SERVER_CRASH_FPS", stock)
    script = [
        turn(explore("fix", {"max-num-seqs": 1664})),
        turn(finish()),
        turn(finish()),
        turn(finish()),
    ]
    coordinator = run_session(cfg, script)
    state = coordinator.state
    history = [h["phase"] for h in state.phase_history]
    assert "ENABLEMENT" in history
    assert state.current_metric is not None and state.stack[0].name == "fix"
    assert state.phase == "CLOSE"


def test_enablement_gives_up_after_the_configured_attempts(tmp_path: Path, monkeypatch):
    cfg = make_cfg(tmp_path, None)
    from rsi_ascend.stack import base_stack_config, with_change

    stock = fingerprint(base_stack_config(cfg))
    crashing = [stock] + [with_change(base_stack_config(cfg), {"set_args": {"max-num-seqs": 100 + i}})[1] for i in range(6)]
    monkeypatch.setenv("RSI_MOCK_SERVER_CRASH_FPS", ",".join(crashing))
    script = [turn(explore(f"fix{i}", {"max-num-seqs": 100 + i})) for i in range(4)] + [turn(finish()) for _ in range(3)]
    coordinator = run_session(cfg, script)
    assert coordinator.state.phase == "CLOSE"
    assert coordinator.state.current_metric is None
    assert coordinator.state.counter("enablement_attempts") == 3


def test_resume_of_a_closed_session_is_harmless(tmp_path: Path):
    cfg = make_cfg(tmp_path, None)
    script = [turn(finish("nothing to do")), turn(finish()), turn(finish())]
    first = run_session(cfg, script)
    assert first.state.phase == "CLOSE"
    again = Coordinator(cfg, backend=MockBackend([])).run()
    assert again.phase == "CLOSE" and again.session_id == first.state.session_id


def test_planner_backend_failures_end_the_phase(tmp_path: Path):
    cfg = make_cfg(tmp_path, None)
    coordinator = Coordinator(cfg, backend=MockBackend([]))  # no scripted turns: every reply is empty
    coordinator.run()
    state = coordinator.state
    assert state.phase == "CLOSE"
    assert state.counter("empty_turns") >= 3 or state.stop_reason


def test_agent_kernel_backend_links_msagent_and_preserves_artifacts(tmp_path: Path, checkout: Path):
    msagent = tmp_path / "msagent"
    skill = msagent / "skills/operator/ops-performance-tuning"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: ops-performance-tuning\n---\n", encoding="utf-8")
    (skill / "scripts/env_check.sh").write_text("# environment check\n", encoding="utf-8")
    cfg = make_cfg(
        tmp_path,
        checkout,
        **{"cannbot.kernel_backend": "agent", "msagent.skills_root": str(msagent)},
    )
    script = [
        turn(finish("framework done")),
        turn({"intent_type": "delegate_kernel", "payload": {"kernel": "aclnnFlashAttentionScore", "backend": "agent", "evidence": "45%"}}),
        {
            "task": {
                "text": "optimized",
                "files": {
                    "vllm_ascend/ops/triton/tuned.py": "# tuned\n",
                    "tuning_artifacts/aclnnFlashAttentionScore/comparison.md": "# mock comparison\n",
                },
                "done": {"status": "done"},
            }
        },
        turn(finish()),
        turn(finish()),
        turn(finish()),
    ]
    coordinator = run_session(cfg, script)
    events = [json.loads(line) for line in (coordinator.work_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    kernel_events = [event for event in events if event["event"] == "kernel_task"]
    assert kernel_events and "ops-performance-tuning" in kernel_events[0]["skills_linked"]
    attempts = [a for a in coordinator.state.attempts if a.lever == "kernel"]
    assert attempts and attempts[0].status in (KEEP, REVERT, STACK)
    assert list((coordinator.work_dir / "kernel").rglob("comparison.md"))
    assert list((coordinator.work_dir / "kernel").rglob("specialist_done.json"))
