# dsh-rsi-ascend

DeepSeek Harness plugin for driving the standalone **rsi-ascend** CLI from chat.

It registers seven tools:

| Tool | Purpose |
|---|---|
| `rsi_ascend_demo` | Create and run an isolated offline demo in a temporary directory. |
| `rsi_ascend_init` | Write a real or mock target file. |
| `rsi_ascend_check` | Validate a target file and, optionally, the agent backend and host. |
| `rsi_ascend_run` | Start or resume a tuning session as a background job. |
| `rsi_ascend_status` | Read a background job or query a target's saved session state. |
| `rsi_ascend_stop` | Stop a background tuning job and its process group. |
| `rsi_ascend_visualize` | Generate a self-contained interactive HTML report with metric history, phase timeline, attempt outcomes, accepted stack, kernel heads and log evidence. Set `png: true` to also render TTFT/TPOT/QPS charts as a PNG for direct display. |
| `rsi_ascend_report` | Regenerate `report.md` and `summary.json` for a target. |

## Install into DSH

1. Install the standalone CLI on the machine that will execute tuning:

   ```bash
   pip install ./rsi_ascend-0.2.0-py3-none-any.whl PyYAML
   rsi-ascend --version
   ```

2. In DSH, open **Plugins** and add this package directory (`dsh-rsi-ascend`). Enable **RSI Ascend tuning**.

3. Start a new chat and ask, for example:

   > 运行一次 RSI 离线演示，并把报告路径给我。

   > 检查 /path/to/target.serving-only.yaml，然后后台启动调优，稍后告诉我进度。

   > 停止刚才那个调优任务。

   > 把刚才的调优过程生成可视化 HTML 报告。

The CLI and target host are still required. This package does not bundle vLLM-Ascend, CANNBot, models, or agent credentials.

## Configuration

The bundle row accepts:

- `command`: CLI executable, default `rsi-ascend`.
- `argsPrefix`: arguments inserted before the subcommand. For a uv source checkout, use `command: uv` and `argsPrefix: ["run", "rsi-ascend"]`.
- `cwd`: base directory for relative target paths; default is the current working directory.
- `syncTimeoutMs`: timeout for init/check/report/demo, default 120000 ms.
- `runTimeoutMs`: maximum background run duration, default 21600000 ms (6 hours).
- `remote`: optional SSH execution with `host`, `user`, `port`, `key`, and remote `cwd`. When `remote.host` is set, the plugin invokes `rsi-ascend` on that host, and remote background jobs use `setsid/nohup` plus PID, exit-status and log files.

### DSH local analysis, Ascend remote execution

For the scenario where DSH analyzes and decides locally while the remote server only applies changes and runs deployment/benchmark validation:

1. Install `rsi-ascend` and the planner CLI on the **DSH workstation**.
2. Leave `remote.host` null and use a target such as `examples/target.serving-only.yaml` with:

   ```yaml
   executor:
     kind: ssh
     ssh:
       host: ascend-server.example.com
       user: ascend
       port: 22
       key: C:/Users/you/.ssh/id_ed25519
       remote_work_dir: /work/rsi-execution
   ```

3. Keep `session.work_dir` on the DSH workstation. `remote_work_dir` is only the server's execution scratch space for server logs, benchmark results and validation artifacts.
4. `rsi_ascend_run` starts the local coordinator in the background. The coordinator sends commands to the remote host and reads measurements back for local decisions.

This is the recommended mode when **all tuning analysis must stay local**. It supports serving configuration experiments, paired local/remote source worktrees, remote operator build/package/isolated-install/validation, and remote profiling CSV readback for local analysis. The full CANNBot agent workflow remains excluded because it performs its own analysis on the execution host.

The optional `remote.host` plugin setting instead runs the entire CLI on the server. That mode is only for users who also want the coordinator and analysis to live there; it is not the analysis-local scenario.

## Execution boundaries

- `rsi_ascend_run` can start inference servers and consume NPUs. Review the target first.
- Full CANNBot Triton work requires `executor.kind: local` on the Ascend host and `opencode`, `claude`, or `codex` as `cannbot.provider`.
- Relative target paths resolve against `cwd`, never against the plugin directory.
- Job output is capped and returned as a tail. Full reports remain in the target's `session.work_dir`.
- Unloading the plugin stops all jobs it started.
- For password-only SSH or containerized deployment, set `executor.ssh.password_env` / `container.ssh.password_env` in the target and install `paramiko`. Password values come only from the DSH host process environment; container create/reuse/readiness/cleanup commands and the in-container deployment script are supplied by the target file.
