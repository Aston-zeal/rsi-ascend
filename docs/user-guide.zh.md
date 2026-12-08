# rsi-ascend 使用者手册

这份手册面向拿到 rsi-ascend 后准备直接使用的人，不要求了解 harness 内部实现。

## 1. 你能用它做什么

rsi-ascend 用来迭代调优一套 **vLLM-Ascend 推理服务**。它支持三种使用深度：

1. **只做 serving 参数调优**：调整 `vllm serve` 参数、`--additional-config` 和环境变量。最简单，建议先从这里开始。
2. **源码补丁**：在 vLLM-Ascend 的隔离 worktree 中修改源码，实测有效才保留。
3. **完整 CANNBot Triton 插件**：对已有 NPU Triton kernel 运行 CANNBot `triton-op-generator` Phase 0–7，再把通过门禁的实现放回 vLLM-Ascend 做端到端复测。

**所有性能数字都来自真实测量。** agent 提出的加速预期、CANNBot 的算子级加速比，都不能直接替代服务级验收结果。

## 2. 拿到项目后怎么安装

### 方式 A：wheel 安装（推荐）

维护者构建 wheel：

```bash
cd <rsi-ascend源码目录>
uv build
# 产物：dist/rsi_ascend-<版本>-py3-none-any.whl
```

把 `dist/` 里的 wheel 拷给使用者。使用者在目标机器上执行：

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install ./rsi_ascend-<版本>-py3-none-any.whl PyYAML
rsi-ascend --version
```

`PyYAML` 用于读取 YAML 目标文件。如果只使用 JSON 配置，可以不装。

### 方式 B：源码使用

拿到 Git 仓库或源码压缩包后：

```bash
cd <rsi-ascend源码目录>
uv sync
uv run rsi-ascend --version
```

也可以使用 `pip install -e ".[yaml]"` 后直接调用 `rsi-ascend`。

## 3. 先跑离线演示，确认安装没问题

离线演示不需要 NPU、CANN、模型或 agent CLI，适合在安装后立即检查：

```bash
rsi-ascend init --mock --out target.mock.yaml
rsi-ascend check --target target.mock.yaml
rsi-ascend run --target target.mock.yaml
```

成功后查看：

- `runs/mock-demo/report.md`
- `runs/mock-demo/summary.json`

这些数字是**模拟数据**，只用于证明安装和闭环逻辑正常，不代表真实性能。

## 4. 第一次做真实 serving 调优

### 4.1 准备环境（DSH 本机分析，昇腾服务器执行）

**DSH 本机**负责协调器、规划 agent、调优分析和实验判定；**远端服务器**只执行启动参数/代码改动、起服、压测和验证。

在本机安装 `rsi-ascend`，并准备一个规划 agent：

- `dsh`（DeepSeek Harness 无头模式），或
- `claude`（Claude Code），或
- `codex`（Codex CLI）。

对应 CLI 必须已经安装并配置好模型凭据。rsi-ascend 不负责安装这些 CLI，也不会把 API Key 写进目标文件。

在昇腾服务器上确认：

```bash
npu-smi info
python -c "import vllm_ascend, torch_npu"
vllm bench serve --help
```

同时检查本机能够通过 SSH 执行这些命令：

```bash
ssh ascend@ascend-server.example.com "npu-smi info"
ssh ascend@ascend-server.example.com "vllm bench serve --help"
```

### 4.2 修改起步配置

复制 [examples/target.serving-only.yaml](../examples/target.serving-only.yaml)，至少修改：

- `model.path`：**服务器上的**模型目录或可访问的模型 ID；
- `hardware.visible_devices`：允许使用的 NPU；
- `session.work_dir`：**本机**会话输出目录，保存分析、状态和报告；
- `executor.ssh`：服务器 SSH 信息；
- `executor.ssh.remote_work_dir`：**服务器上的**执行目录，保存服务日志、压测结果和验证产物；
- `base`：当前实际部署配置，它会作为所有实验的基线；
- `agent.backend`：本机已经安装好的规划 agent。

若服务器使用容器，并且容器只支持密码 SSH，另见 [docs/remote-execution.md](remote-execution.md) 的“密码 SSH 与容器”一节。
你需要提供容器创建/存在检查/就绪命令和容器内部署脚本；密码只通过本机环境变量注入。

该配置默认：

- 只调 serving 参数；
- 不改源码、不调用 CANNBot、不做量化或投机解码；
- 暂时关闭 profiling 和精度命令，便于先打通环境。

### 4.3 校验并运行

```bash
rsi-ascend check --target target.serving-only.yaml
rsi-ascend run --target target.serving-only.yaml
```

运行中断后，**用同一条 `run` 命令恢复**。不要手工编辑 `state.json`。

查看状态：

```bash
rsi-ascend status --target target.serving-only.yaml
```

第一次真机联调建议单周期、较少请求数；确认基线、起服、压测都正常后，再增加 `workload.num_prompts` 和预算。

## 5. 使用完整 CANNBot Triton 插件（不适用于“分析全部在本机”的场景）

完整 CANNBot 插件内部也包含承担设计、分析和优化决策的 agent。若你的要求是**所有调优分析都留在 DSH 本机**，
就不能把完整插件直接放到服务器上执行；它当前需要协调器和 agent 与 NPU 同机运行。

以下步骤只适用于你允许协调器和算子分析也在昇腾服务器本地执行的情况。若必须保持本机分析，
请使用第 4 节的 serving 参数闭环；若需要源码和算子优化，使用
[examples/target.remote.operator.yaml](../examples/target.remote.operator.yaml)，它保持本机分析、远端执行。
完整 CANNBot 插件的“本地分析、远端执行”拆分仍需单独实现。

### 5.1 额外准备

除了上面的 serving 环境，还需要：

1. `framework.checkout` 指向 vLLM-Ascend 的 git 源码目录；
2. `cannbot.root` 和 `cannbot.skills_root` 指向本地检出：

   ```bash
   git clone --recurse-submodules --shallow-submodules https://gitcode.com/cann/cannbot.git /opt/cannbot
   git clone --depth 1 https://gitcode.com/cann/cannbot-skills.git /opt/cannbot-skills
   ```

3. Node.js ≥20；
4. `opencode`、`claude` 或 `codex` 中至少一个可供 CANNBot orchestrator 使用；
5. `kernel.target_path` 指向 `vllm_ascend/ops/triton/` 下已经存在的 NPU Triton kernel；
6. `executor.kind: local`。完整插件当前不支持 SSH 远程执行。

注意两套 agent 配置的区别：

| 配置 | 作用 | 可选值 |
|---|---|---|
| `agent.backend` | rsi-ascend 的规划 agent | `dsh`、`claude-code`、`codex` |
| `cannbot.provider` | 完整 CANNBot 插件的执行 agent | `opencode`、`claude`、`codex` |

**CANNBot orchestrator 的 provider 不支持 `dsh`。**

### 5.2 修改完整插件配置

复制 [examples/target.cannbot-triton.full.yaml](../examples/target.cannbot-triton.full.yaml)，至少修改：

- `model.path`
- `framework.checkout`
- `kernel.target_path`
- `cannbot.root` / `cannbot.skills_root`
- `cannbot.provider`
- `base` 与 `workload`

`cannbot.install_plugin: true` 会在每次委托的隔离项目目录中安装插件，不做全局安装。`skip_dependency_repos: true` 可跳过知识库克隆，进入 KB 降级模式；也可以设置 `cannbot.knowledge_root` 使用已有知识库。

### 5.3 运行与验收

```bash
rsi-ascend check --target target.cannbot-triton.full.yaml
rsi-ascend run --target target.cannbot-triton.full.yaml
```

完整插件耗时可能很长。`cannbot.plugin_timeout_s` 默认 7200 秒，会话预算还要能容纳一次服务级测量，建议从 `session.budget_minutes: 360` 开始。

只有满足以下条件，最终代码才会同步回 worktree：

- 完整工作流通过；
- `summary.json` 中 `success=true` 且 `opt_iterations>=1`；
- 全部必测精度用例通过；
- 单 launch 启用时，`output/launch_path.json` 终检通过且 SHA 一致。

随后还会进行 vLLM-Ascend 服务级复测。**插件完成不等于配置会被 KEEP。**

## 6. 结果文件在哪里

`session.work_dir` 下：

| 文件 / 目录 | 内容 |
|---|---|
| `report.md` | 最终配置、总收益、全部实验及判定原因 |
| `tuning-report.html` | 交互式可视化：TTFT avg/p50、TPOT avg/p50、QPS、主指标、阶段时间线、实验明细、堆栈、热点和日志；通过 `rsi_ascend visualize` 生成 |
| `tuning-metrics.png` | 同一记录的多面板统计图，适合聊天、文档和汇报；使用 `rsi_ascend visualize --png` 生成 |
| `summary.json` | 供脚本读取的摘要 |
| `state.json` | 会话状态，恢复运行使用，不要手改 |
| `events.jsonl` | 协调器事件日志，包括拒绝原因和每次判定 |
| `measurements/` | 各次服务测量产物 |
| `kernel/<attempt>/` | 算子调优证据；完整插件还包括安装、orchestrator 和 poll 日志 |
| `worktrees/` | 被 KEEP 的源码 / 算子 worktree；REVERT 的会被清理 |
| `recipe_kb.sqlite3` | 跨会话 Recipe 知识库 |

判定含义：

- **KEEP**：变更新基线；
- **STACK**：暂随堆栈保留，周期结束时整体验证；
- **REVERT**：回滚，不进入最终配置；
- **DENIED**：意图未通过策略门禁，原因见 `events.jsonl`。

配置 `objective.incremental_improvement: true` 后，只要有业务指标的改善超过测量噪声或由重复轮次证实、其余指标没有明显回退，并且精度通过基线门禁，就可以保留这一步。最终业务 SLO 单独记录，后续源码和算子试验从已保留的改动继续迭代。

## 7. 常见问题

| 问题 | 处理方法 |
|---|---|
| `time_budget` 拒绝实验 | 增大 `session.budget_minutes`，或缩短 workload / 减少 repeats。完整 Triton 插件建议至少 360 分钟。 |
| 基线无法起服 | 查看 `events.jsonl` 的 `launch_failed` 和 `measurements/` 中的服务日志，先修正 `base`。 |
| `agent backend not found` | 安装并配置 `dsh` / `claude` / `codex`；或者先跑 mock 演示。 |
| CANNBot provider 不可用 | `cannbot.provider` 只能是 `opencode` / `claude` / `codex`，不能写 `dsh`。 |
| 完整插件没有 `summary.json` | 查看 `kernel/<attempt>/install.log`、`orchestrator.log` 和 `poll.log`，先手动跑通一次插件安装与 Mode C 流程。 |
| 产物被拒绝 | 检查 `success`、`opt_iterations`、最终精度计数和单 launch 门禁；不要把其他目录的旧 summary 当成本次结果。 |
| 收益被 REVERT | 可能是性能回退、SLO 或精度失败，也可能处于测量噪声带；以报告中的实测原因说明为准。 |

## 8. 当前验证边界

- 离线测试和 wheel 安装后的离线演示可以独立运行。
- SSH 模式的 serving 参数闭环已区分本机分析目录和远端执行目录，压测结果和启动日志可通过 SSH 读回本机；真实环境仍需首次联调。
- **当前 SSH 支持范围**：serving 配置改动、远端源码 worktree、算子编译/打包/隔离安装、profiling 回读、benchmark 和结果判定。
- 完整 CANNBot agent 工作流不包含在“分析全部在本机”的模式中；其内部 agent 会自行分析和决策。
- 真实 vLLM-Ascend、CANNBot 完整插件、msAgent、kg-tools 和各 agent CLI 的对接仍需要在你的昇腾环境做首次联调。
- 第一次用于生产配置前，先用小模型、单周期、较少请求验证：基线可重复、回滚干净、精度命令可信、报告中的数字与原始压测一致。
