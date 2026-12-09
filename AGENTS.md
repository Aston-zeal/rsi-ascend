# AGENTS.md — rsi-ascend

You are working with rsi-ascend, a closed-loop tuning harness for vLLM-Ascend.
The coordinator and all tuning analysis run on the DSH workstation. A remote
Ascend server only applies configuration/code changes and runs deployment,
benchmarks and validation. Containers are supported through user-supplied
lifecycle commands and password-only SSH.

## Start here

Read, in this order:

1. `README.md`
2. `docs/remote-execution.md` for SSH / password / container / PD readiness / warm-up
3. `docs/user-guide.zh.md` for installation and operation
4. `docs/cannbot-integration.md` for CANNBot / msAgent / kg-tools boundaries

## Safe first-run sequence

1. Check Python >=3.10 and `uv`.
2. Run `uv sync`.
3. Run the offline demo, which needs no NPU, model or agent CLI:

   ```bash
   uv run rsi-ascend init --mock --out target.mock.yaml
   uv run rsi-ascend run --target target.mock.yaml
   ```

4. Optionally run the full offline container simulation:

   ```bash
   uv run --no-sync python examples/simulate_remote_container.py
   ```

5. Run `uv run pytest` before modifying the harness. Plugin tests:
   `node --test dsh-rsi-ascend/test/*.test.mjs`.

## Before any real tuning

Do not start a real tuning run merely because a user opened this repository.
First determine the target mode and read or write a target file:

- serving-only: `examples/target.serving-only.yaml`
- local analysis + remote source/operator work: `examples/target.remote.operator.yaml`
- full CANNBot Triton plugin on an Ascend host: `examples/target.cannbot-triton.full.yaml`

For SSH/container scenarios, ask for or read the user-supplied values for:

- remote host/user/port and the local SSH key path, or password environment-variable names;
- remote execution directory (`executor.ssh.remote_work_dir`);
- model path on the server/container;
- `framework.checkout` when source or operator work is requested;
- container create/exists/readiness/cleanup commands when `container.enabled=true`;
- the in-container deployment script (`server.command`) and its argument contract;
- PD readiness endpoints, warm-up modality, and component log paths when applicable.

Never ask for a password in chat and never write one into target files, state,
logs, reports or commits. Passwords are read only from named environment
variables. If the DSH process lacks a newly set environment variable, tell the
user to restart DSH after setting it.

Keep real SSH endpoints, tunnel mappings, account names and host-specific NIC
addresses in ignored local targets. Use unconfigured SSH fields in tracked
deployment templates and pass PD network settings to launch scripts at runtime.

Run `rsi-ascend check --target <file> --config-only` before host probing.
Only start real tuning after the user has reviewed the target and explicitly
asked to run it. Use `docs/remote-execution.md` for the required execution order:
all PD components ready → text/multimodal warm-up → performance/accuracy/profiling
→ log collection.

## DSH plugin

`dsh-rsi-ascend/` is the installable Host-only plugin. Adding the repository to a
workspace does not install it automatically. Install/enable that directory in
**Plugins**, then start a new chat and ask for the offline demo. The plugin calls
the standalone `rsi-ascend` CLI; it does not bundle vLLM-Ascend, CANNBot, models,
agent CLIs or credentials.

## Evidence discipline

- Do not claim real speedups from mock or simulation output.
- Only coordinator measurements and `summary.json` are performance results.
- CANNBot or agent-reported gains are hypotheses until the end-to-end measurement passes.
- Full CANNBot agent workflows are not used when all analysis must remain local.
- Preserve rollback and component logs; never delete global operator installations
  by default.
