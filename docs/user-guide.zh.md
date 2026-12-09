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

## 以 Decode TPOT 为主目标

以下片段合并到已有的业务 target，用新的 `session.work_dir` 启动。示例中的 2.15 是整机每秒发出的请求数，验收用各轮实际完成请求数折算的物理卡 QPS。8 卡 16 die 的分母填 8。

```yaml
server:
  total_cards: 8
workload:
  request_rate: 2.15
  input_len: 12000
  output_len: 700
  num_prompts: 100
objective:
  primary_metric: tpot_avg_ms
  incremental_improvement: true
  min_round_qps_per_card: 0.2
  accuracy:
    tolerance: 0
    tolerances: {gpqa: 0, mme: 0}
slo:
  ttft_p50_ms: 550
  tpot_avg_ms: 9
  min_qps_per_card: 0.2
```

保留 target 已配置的 GPQA、MME 评测命令和 15 图请求文件。协调器逐请求核对服务端 token 数，并逐轮检查完成吞吐。已满足的 TTFT p50 约束继续生效。尚未达到最终 SLO 时，稳定的中间收益仍可进入下一轮。TPOT 主目标的正收益表示耗时下降百分比。当前 SLO 实现对两个延迟阈值均使用严格小于。

开启 `bench.business_mm_stage_metrics` 后，规划器从有计数器的压测轮中计算各角色按样本数加权的排队、Prefill 和 KV 传输均值，以及每次 draft 接受的草稿 token 数。PD 设备 profiling 的 `by_role.*.moe_overlap` 按导出文件和设备记录专家 GEMM、dispatch/combine 和集合通信的区间并集及交集，单位为微秒。输入 CSV 需要带微秒时间戳和时长。通信落在专家 GEMM 之外的时间仍可能被其他计算覆盖。

`evidence.identity_commands` 可配置命名的只读采集命令。协调器在服务就绪后、每次测量开始前执行，每条命令仅输出一个 64 位十六进制 SHA-256。可以分别记录镜像、权重清单、P/D 实际加载的算子和拓扑。保留键 `workload` 绑定业务输入，候选与参考的该项摘要必须一致。例如：

```yaml
evidence:
  identity_commands:
    workload: "sha256sum /data/rsi-ascend/business-mm/requests.json | cut -d ' ' -f 1"
```

请求文件包含可变 URL 时，请让采集命令覆盖图片内容清单。摘要覆盖范围由命令实际读取的内容决定。新会话也会保存 target 关键字段的配置指纹；旧状态文件缺少该信息时按原方式恢复。

`summary.json` 记录运行时摘要、测量次数、测量占用的物理卡小时和首次保留主目标正收益时累计的测量卡小时。这里的卡时按测量调用的墙钟时间乘以配置的物理卡数估算，包含该次服务启动、预热、压测、精度和停止，独立 profiling、编译和 agent 规划另计。mock 服务不输出物理卡小时。

### 离线回放 A3 W8A8 Decode

`replay-decode` 在本地读取归档的 target-step-profile、target-operator-profile、MoE-target-counters、target-completed-QPS 和 MoE-kernels.zip。它核对 rank、形状、计数、控制版本及每轮实际负载，生成决策明细和 CANNBot 工作流。准备包不会启动 CANNBot 或访问 NPU。

```sh
rsi-ascend replay-decode --archive ./outputs --out ./w8a8-replay --control moe-prefix --execution-dir /probe/rsi-decode-replay --code-dir /probe/rsi-decode-source
```

此回放适配该归档的 CloudMoeFusion 格式。它比较通信独占的典型区间和专家 MAC/MTE2 活动估计来安排实验。两个量含义不同，排序可用于选第一项实验，收益由 A/B 决定。单一 MTP 深度只支持计算验证成本固定时所需的 token 数。重复运行时使用新的输出目录。执行机路径只写入任务单，实际资源可用时再将包放入该目录、准备匹配镜像的隔离源码和 OPP。包中 `launch.sh` 调用项目已有的 CANNBot orchestrator，`compare.py` 检查 EP8 全 rank 输出、专家计数和两轮 A/B 时间区间。

可选的 `--mtp-trial trial.json` 接受只改草稿深度的对照结果。顶层字段 `only_change` 填 `num_speculative_tokens`，`kernel_sha256` 填实际对照算子的摘要；`request_file_sha256`、`model`、`topology`、`images_per_request`、`max_concurrency`、`hardware` 与基线一致。`runs` 使用 target-completed-QPS 的单轮字段，至少提供两轮。若每轮满足负载和 TTFT 限制、TPOT 均优于最快的控制轮，且每轮验证产出均提高，回放会优先提出独立的 MTP 复验。正式保留仍须通过协调器端到端评测和精度门禁。

### 从归档判断进入协调器实验

在增量 TPOT target 中设置 `profile.decode_replay_decision` 为回放产生的 `decision.json`。相对路径以 target 文件所在目录为基准。设置 `evidence.identity_commands.workload` 和 `operator`，分别采集实际请求文件和实际加载的控制算子 SHA-256。协调器核对模型名、物理卡数、两个摘要和当前堆栈，然后通过原有策略、CANNBot 桥接、隔离 worktree、端到端测量和精度门禁派发实验。所用归档由会话指纹绑定。当前自动派发支持专家 GEMM 与通信重叠两个方向。

专家 GEMM 的性能判定为无可测收益或性能回退时，协调器在同一 KERNEL 阶段自动派发通信重叠任务，再次经过预算检查。精度、负载口径、启动及构建失败分别保留原判定原因。任务、测量和下一步保存在 `kernel/<attempt>/decode-experiment.json`、`state.json` 和 `summary.json`。两个实验之间可恢复；若在执行中异常退出且没有已保存的判定，先检查在途任务的日志和 worktree，以免重复执行。

离线分支演练可运行 `python -m examples.simulate_decode_route --archive ./outputs --decision ./outputs/W8A8-Decode-CANNBot-replay/decision.json --out ./simulation`。该入口使用本地模拟服务与专家后端，读取已有控制组轮次和精度，向候选注入已声明的结果。输出目录须为新目录。平收益场景会在两项实验之间中断一次，再重新创建协调器继续。

### Decode MTP 深度对照

归档路由在专家 GEMM 和通信重叠均因端到端性能被拒绝后，可进入 `mtp`。协调器检查当前阶段预算、speculative lever、控制组精度、当前生效的草稿深度和逐轮 Decode verification 计数。对固定深度，按接受前缀模型估算加深一层的乐观收益上限；上限落在测量噪声内就跳过。已有匹配深度对照、且回放优先推荐 MTP 时，也可直接独立复验。

MTP 使用 PD 启动脚本已有的 `RSI_PD_DECODE_MTP_TOKENS`，只改变 D 的草稿深度。业务 benchmark 根据 target 中声明的 P/D readiness 地址采集同一批定时轮的 counters。更新执行环境时需要同步 benchmark 和 PD 计数器脚本。各轮实际提议数须与验证次数和所测深度一致，角色集合也须能与控制组对齐。每轮平均产出用 `1 + sum(accepted_tokens) / sum(drafts)` 计算。端到端 TPOT 改善、完成吞吐、TTFT 和 GPQA、MME 门禁共同决定保留。跳过原因、两组深度和产出写入 `summary.json` 的 `decode_route`。

新生成的 W8A8 回放包包含 `callsite-contract.json`，逐 rank 记录生产调用的完整输入形状、次数、设备时长中位数及探针覆盖情况。生产逐专家 token 分布、运行时步长和同路由的探针对照耗时若无证据则记为 null。当前已识别的 EP8 探针会在计时前记录每个 rank 的本地专家 token 数。CANNBot 修改候选源码时，输入生成器、比对程序、构建参数和复现基线所用补丁保持固定；使用决策记录中的 SHA-256 运行 `rsi-ascend verify-probe --bundle <包目录> --sha256 <摘要>` 可检查这些文件。协调器会在接收新格式回放包以及委托算子实验前后校验本地文件。

### 比较生产与控制探针的专家分布

`compare-probe-routing --bundle <回放包> --sha256 <固定契约摘要> --production <采样.json> --control-probe <A1或A2目录> --out <报告.json>` 按同一次算子调用比对 8 个 EP rank，每个向量按本地专家编号排列，长度为 64。生产文件包含 `contract_sha256`、`control_object_sha256`、`workload_sha256`、`data_kind` 和 `calls`。每个 call 带有唯一 `id`、契约中的完整 `input_shapes` 和 `tokens_per_local_expert`（键为字符串 0 至 7）。采样端负责对齐同一层、同一步、同一次调用及 EP rank 映射。控制探针目录包含 8 个原始 rank JSON 和 `provenance.json`；后者记录契约和算子摘要、`leg`、`data_kind` 以及按 EP rank 编号的文件 SHA-256 映射 `probe_rank_sha256`。采集方应根据加载的控制产物记录身份。历史探针只有计数摘要而没有原始向量时，需要新版探针输出。

报告逐个列出相同形状的探针用例，并计算所有专家的计数绝对差之和，除以两组 token 路由数之和。0 表示每个专家计数完全相同，1 表示完全不相交。该值同时反映总负载和专家分配差异，不自动判定性能。相同计数仍可能有不同的输入排列、激活 mask 或运行时步长。

在 `replay-decode` 加上 `--production-routing <采样.json> --control-probe <目录>` 会将报告和摘要附入同契约的实验包；任一来源标记为 synthetic 时，报告保留 synthetic 标记。可运行 `python -m examples.simulate_probe_routing --bundle <已有回放包> --out <新目录>` 生成一组带标记的离线输入和报告，查看完整文件格式。

### Decode 小收益的跨会话晋升与中断恢复

归档 Decode 回放以 TPOT 为主指标并启用增量优化时，在噪声带内取得正收益、逐轮完成率和 QPS、TTFT 及 GPQA/MME 达标的候选可保留在本会话。收尾时 coordinator 独立启动 A1、B1、B2、A2，其中 A 为首个小收益改动前的控制栈，B 为最终候选栈。每次启动均压测并跑精度；两对的 TPOT 都下降、两套精度均守住且加载的工作负载和算子摘要匹配，才将复验后的候选 TPOT 写入配方库。查看 summary.json 的 decode_promotion（promoted 或 unconfirmed）及各轮证据。预算不足或复验不通过时，保留本地候选和原有配方。

用原 target 和工作目录继续 run 可复用已完成的压测轮次。AscendC orchestrator 和完整 Triton 插件可按原 workflow 工作目录重新读取判定；会话、父版本、任务或输入发生变化会阻止旧结果进入当前实验。源码/安装正在集成、尚未保存测量断点，或使用无重连接口的 agent 时，仍需核查原任务。不要并发运行同一个 Decode 工作目录。

归档 Decode 算子候选在 state.json 和 decode_route.history 中记录 source_snapshot。用 `rsi-ascend restore-decode-source --checkout <本地仓库> --base-commit <提交> --patch <candidate.patch> --sha256 <摘要> --out <新目录>` 可在拥有该提交的新会话恢复源码。部署所需的算子二进制仍需按原环境构建或取回，并验证实际加载摘要。

有源码快照的 Decode 候选在测量前后和写入配方库前会核对 Git 基线提交、归档补丁 SHA-256 和当前工作树差异。可续跑的实验在每个正式压测轮次结束后以及精度测量结束后，重新执行目标文件的 evidence.identity_commands。只有摘要与本次启动一致的轮次才进入断点；缺少逐轮校验标记的旧断点会重新测量。算子摘要所覆盖的对象由目标文件的采集命令决定。

### 单 die Roofline 性能模型

运行 `rsi-ascend roofline --input examples/roofline.synthetic.json --out roofline.json` 可复算合成示例。hardware 指定 SoC、精度、单 die 的稠密算力（十进制 TOP/s）、HBM 带宽（十进制 GB/s）、来源及口径。specified 为规格值，calibrated 为指定环境的实测参考峰值，synthetic 仅用于模拟。每个 sample 对应一个 die 上的一次调用，给出运算数或各个实际 GEMM 的 M、N、K，以及同范围 HBM 读写字节总和。一次乘加计 2 ops。对于 MoE，M 是相应专家实际收到的 token 数。若用理论访存量要标记 modeled，并在 source 声明缓存复用、权重读取等假设。

令 I=ops/HBM 字节，吞吐上限为 min(计算峰值, HBM 带宽 × I)，理想耗时为计算和访存所需时间的较大者。可选 duration_us 用于计算实测吞吐和达到模型上限的比例。above_model_ceiling 提示核对口径、峰值或缓存假设。单 die 输入不可混用整卡、整机峰值；专家 GEMM 的 ops、访存量、时长必须属于同一范围。融合算子总时长不能冒充内部 GEMM 的时长。该模型未计入 HCCL、分发、同步及跨算子重叠，算子余量不能直接换算成 TPOT。

在 W8A8 回放添加 `--roofline-input <json>` 会将模型结果及输入摘要写入 decision.json 和 CANNBot 实验单。除示例字段外，输入须给出对应的 kernel_sha256、workload_sha256，各样本的 rank 使用归档里的完整名称。没有配套数据时回放会列出补采项，沿用原有 profiling 排序。上机前可先用合成样本验证单位和判断分支。

### 固定负载下的 SLO 容量

`rsi-ascend slo-capacity --input A3-W8A8-target-completed-QPS.json --control moe-prefix --cards 8 --ttft-ms 550 --tpot-ms 9 --out capacity.json` 可离线分析既有 W8A8 业务轮次。分母为 P、D 合计物理卡数，每轮完成 QPS 按完成请求数除以含排空的墙钟时长计算。每个发送速率至少两轮，所有轮均完整完成且同时严格低于 TTFT p50、TPOT avg 门限才算达标。报告取达标档中各档最慢轮的最高完成 QPS/卡，以及重复越线档中最低观测完成 QPS/卡。后者是该轮观察值，不能充当硬件上限。

在现有业务 target 上启用以下配置，保留原有模型、请求文件、并发上限、P/D 形态及物理卡数。每档重启服务、按原 warmup 和 repeats 压测，仅改变整套服务的发送 RPS。sweep.capacity 是可选项，启用时至少配置两轮正式测量以及两个正的延迟门限。

```yaml
slo:
  ttft_p50_ms: 550
  tpot_avg_ms: 9
sweep:
  enabled: true
  capacity:
    start_rps: 1.9
    min_rps: 0.25
    max_rps: 3.0
    max_points: 8
    resolution_rps: 0.05
```

只有通过点时提高发送速率，只有失败点时降低速率，有两侧数据后按发送速率二分。抵达配置范围、精度、点数或预算限制后结束。报告随 summary.json 和 report.md 保存。模型假设相邻档位的逐轮最差延迟随负载局部线性变化，用最先碰线的指标在两档实际完成 QPS/卡中位数之间插值。单档、重复轮结果矛盾、达标状态逆转、完成速率倒挂或边界有请求失败时不报告数值估计。这个结果针对指定请求分布、并发上限和压测时长；稳态到达流量需要相应的长时间窗口另行验证。容量扫描不更改配方和精度晋升判定。

### 离线性能评估报告

W8A8 的 replay-decode 会在输出目录生成 performance.html，双击即可离线查看或从浏览器打印。页面并列呈现单物理卡容量、TTFT/TPOT 门限、单 die Roofline 和归档融合算子设备耗时。附匹配的 --roofline-input 时会显示双对数上限图及各算子的理论吞吐、理想耗时、样本耗时和达成率；缺证据时列出补采项。独立运行 slo-capacity 或 roofline 时，通过 --html <报告.html> 可同时输出对应页面。启用容量扫描的会话收尾时也会生成 performance.html；当前工作负载和算子摘要与归档对应时附上归档 Roofline。
