---
name: rsi-ascend-driver
description: Operate rsi-ascend, a closed-loop tuning harness for a vLLM-Ascend inference server. Use when asked to start, resume, inspect or troubleshoot an rsi-ascend tuning session on an Ascend NPU host, or to write its target file.
---

# Driving rsi-ascend

rsi-ascend tunes one vLLM-Ascend deployment in closed loops. A coordinator
owns every measurement; a planner agent only proposes experiments. Your job is
to prepare the target file, start the session, and read its report honestly.

## Before you start

Check each item and stop at the first that fails:

1. `npu-smi info` lists the NPU.
2. `python -c "import vllm_ascend, torch_npu"` succeeds in the environment that runs the harness.
3. `vllm bench serve --help` works; it is the default benchmark.
4. The planner agent's command exists (`dsh`, `claude` or `codex`), or use `agent.backend: mock` for a dry run.
5. For source patches or kernel work, `framework.checkout` is a git checkout of vLLM-Ascend.
6. For msAgent-guided operator tuning, the selected local skills contain their `scripts/` and `references/`, and the direct-operator build, correctness and benchmark commands are known.
7. For the full CANNBot `triton-op-generator` plugin, `executor.kind` is `local`, `cannbot.root` is a source checkout, Node.js >=20 is available, and `kernel.target_path` names an existing NPU Triton kernel below `vllm_ascend/ops/triton/`. Reserve at least `cannbot.plugin_timeout_s` plus one serving measurement in the session budget.

## Write the target file

Run `rsi-ascend init --out target.yaml` and edit these keys:

- `model.path`, `session.work_dir`, `session.budget_minutes`: start with a small budget (60 minutes, `max_cycles: 1`) on a new machine.
- `base`: the stock configuration. This is the anchor for every comparison, so make it the configuration that is actually deployed today.
- `workload`, `slo`, `objective`: the benchmark must reproduce the real traffic shape. Set `objective.accuracy.kind: command` and a command that prints one score when accuracy matters.
- `agent.backend`: `dsh`, `claude-code` or `codex`.
- `framework.checkout`, `cannbot.root`, `cannbot.skills_root`, `msagent.skills_root`, `kg_tools`: see `docs/cannbot-integration.md`.
- `kernel.build_command`, `kernel.correctness_command`, `kernel.benchmark_command`: use the operator project's real commands and cases; never substitute a smoke shape or start `vllm serve` from these commands.

Validate with `rsi-ascend check --target target.yaml`. Never invent values for
keys you cannot determine; ask instead.

## Run and resume

```bash
rsi-ascend run --target target.yaml
```

The session writes `state.json` after every step. If it is interrupted, the
same command resumes it. Do not edit `state.json` by hand.

## Read the result

- `report.md` in the work directory: the conclusion, the kept changes, every experiment with its verdict and reason, the kernel heads.
- `summary.json`: the same numbers for programs.
- `events.jsonl`: the coordinator's log; `policy_denied` and `judged` events explain each decision.

Report numbers only as they appear in `summary.json`. A gain that the report
does not show did not happen.

## Troubleshoot

| Symptom | What to do |
|---|---|
| Every intent is denied with `time_budget` | The budget is smaller than one measurement. Raise `session.budget_minutes` or shorten the workload. |
| Baseline fails and the session ends in ENABLEMENT | Read the `launch_failed` observation in `events.jsonl`; fix the stock configuration in `base` and start a new session in a new work directory. |
| Intents denied with `duplicate_config` | The planner repeats itself; this is expected once. If it continues, the planner backend is not reading the attempt table: check its model. |
| Intents denied with `lever_unavailable` | `framework.checkout` is not a git checkout. |
| Full Triton plugin returns no `summary.json` | Read `kernel/<attempt>/install.log` and `orchestrator.log`; check the provider, Node.js, plugin installation and CANNBot knowledge bootstrap. |
| Full Triton plugin artifacts are rejected | Check `summary.json` for `success` and `opt_iterations>=1`, final precision counts, and `output/launch_path.json` for single-launch tasks. |
| Gains stay at STACK and vanish at cycle end | The changes are inside measurement noise. Increase `measurement.repeats` or reduce `measurement.noise_pct` only after confirming the machine is quiet. |
