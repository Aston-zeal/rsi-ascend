# rsi-ascend：面向 vLLM-Ascend 的子迭代闭环调优 harness

rsi-ascend 在昇腾 NPU 上自动迭代调优一个 vLLM-Ascend 推理服务：规划 agent 提出实验，
协调器启动服务、压测、把关 SLO 与精度，决定保留还是回滚，并把结论写入知识库供下次会话使用。

架构借鉴 AMD 的 [Hyperloom](https://github.com/AMD-AGI/Hyperloom)（阶段状态机、协调器掌管测量、
Recipe 知识库、策略门禁）和 [GEAK](https://github.com/AMD-AGI/GEAK)（内核委托、Amdahl 排序、
“干净分离”判据）；算子优化环节支持 [CANNBot](https://gitcode.com/cann/cannbot)、
[msAgent](https://gitcode.com/Ascend/msagent) 的本地专家技能，以及可选的
[kg-tools](https://gitcode.com/agent0/kg-tools) 只读知识检索。

## 给别人使用

在 DSH 中打开本仓库后，仓库级 [AGENTS.md](AGENTS.md) 会引导 agent 先读文档、运行离线演示并检查真实运行前置条件。
它不会代替一次性环境准备，也不会自动启动真实 NPU 调优。

使用者手册见 **[docs/user-guide.zh.md](docs/user-guide.zh.md)**，其中包含 wheel 安装、离线演示、
真实 serving 调优和完整 CANNBot Triton 插件的步骤。

仓库提供两份起步配置：

- [examples/target.serving-only.yaml](examples/target.serving-only.yaml)：只调 serving 参数，不依赖 CANNBot。
- [examples/target.cannbot-triton.full.yaml](examples/target.cannbot-triton.full.yaml)：完整 Phase 0–7 插件（协调器与 agent 在昇腾本机运行）。
- [examples/target.remote.operator.yaml](examples/target.remote.operator.yaml)：本机分析、远端源码/算子编译、隔离安装、profiling 回读与验证。

远端分工的详细说明见 **[docs/remote-execution.md](docs/remote-execution.md)**。
A3 上 Qwen3.8-Flash-Next 的真实部署、验收和性能基线见 **[docs/qwen38-a3-deployment.md](docs/qwen38-a3-deployment.md)**。

维护者可用 `uv build` 生成 wheel；提示词和离线演示脚本会一并打包。

## 核心原则

1. **agent 只提方案，协调器掌管一切测量。** agent 回复里唯一有效的内容是一个 JSON 意图信封；
   它自报的任何加速数字都不会被当作结果。
2. **状态文件是唯一事实来源。** 每一轮规划的提示词都从 `state.json` 重建，中断后可原样恢复。
3. **每个被拒绝的意图都写明规则和提示**，agent 的下一次尝试是修正而不是重复。
4. **收益必须可复现。** 噪声带内的收益不会直接接受；精度始终对比会话的真实基线。
5. **跨会话积累。** 会话结束时把“什么有效、什么失败、踩过的坑”写回 Recipe 知识库，
   下一次相似栈的会话从上次的结论起步，但仍要重新实测。

## 快速开始

需要 Python 3.10 以上。核心代码只依赖标准库；读写 YAML 目标文件需要 PyYAML。

```bash
git clone <this-repo> && cd rsi-ascend
uv sync                                   # 或者: pip install -e ".[yaml]"
uv run rsi-ascend init --mock --out target.mock.yaml
uv run rsi-ascend check --target target.mock.yaml
uv run rsi-ascend run   --target target.mock.yaml
```

这三条命令是完全离线的演示：服务、压测、profiling 和规划 agent 全部由确定性的模拟组件代替，
用于确认安装正确并了解一次会话的流程。结果在 `runs/mock-demo/report.md`。

在昇腾机器上使用真实组件时：

```bash
rsi-ascend init --out target.yaml         # 写出带注释的目标文件模板，按环境填写
rsi-ascend check --target target.yaml     # 校验目标文件、agent 命令行、npu-smi
rsi-ascend run   --target target.yaml     # 运行；中断后用同一条命令恢复
rsi-ascend status --target target.yaml    # 查看阶段、周期和已保留的变更
```

## 调优过程可视化

已有会话不需要重新运行，直接生成交互式 HTML：

```bash
rsi-ascend visualize --target target.serving-only.yaml
# 或指定会话目录
rsi-ascend visualize --work-dir runs/full-remote-simulation/run --png
```

`--png` 会额外生成 `tuning-metrics.png`，将 TTFT avg/p50、TPOT avg/p50 和 QPS 渲染为可直接展示的多面板统计图。
需要 Pillow（`pip install "rsi-ascend[visual]"` 或 `pip install Pillow`）。

报告包含 **TTFT avg / p50、TPOT avg / p50、QPS（requests/s）** 及主指标曲线、阶段时间线、实验结果分布、实验明细、保留堆栈、内核热点和日志证据，输出为 `tuning-report.html`。有 `qps_per_card` 实测值时，HTML 和 PNG 都会绘制单卡 QPS。
DSH 插件也提供 `rsi_ascend_visualize` 工具，可在聊天中说“把刚才的调优过程生成可视化报告”。

## 目标文件里最重要的几项

| 字段 | 说明 |
|---|---|
| `model.path`、`session.work_dir`、`session.budget_minutes` | 必填：模型、会话目录、总预算。 |
| `base` | 出厂配置：`serve_args`（vLLM 启动参数）、`additional_config`（vLLM-Ascend 插件选项）、`env`。它是所有对比的锚点。 |
| `workload`、`slo`、`objective` | 压测负载、延迟目标（`ttft_p99_ms`、`tpot_p99_ms`）、主指标与精度门禁。 |
| `agent.backend` | 规划 agent 的载体：`dsh`（DeepSeek Harness 无头模式）、`claude-code`、`codex` 或 `mock`。 |
| `framework.checkout` | vLLM-Ascend 的 git 源码目录。源码补丁和算子优化在它的隔离 worktree 里进行，不配置则这两层不可用。 |
| `cannbot.root`、`cannbot.skills_root` | 可选：cannbot 与 cannbot-skills 的本地检出。 |
| `msagent.skills_root` | 可选：msAgent 本地检出；作为 CANNBot 主线的 profiling / MFU / 校验补充。 |
| `kg_tools` | 可选：kg-tools 本地检出与 API Key 环境变量名；默认关闭，不联网。 |
| `kernel.*_command` | 算子工程自己的编译、正确性与性能命令；不提供时不得用临时 smoke shape 代替正式基准。 |
| `kernel.target_path` | 完整 CANNBot Triton 插件的输入：待优化的现有 NPU kernel，路径相对于 `framework.checkout`。 |
| `cannbot.plugin_timeout_s` | 完整 Phase 0-7 插件的时间上限，默认 7200 秒；会话预算必须能容纳它。 |
| `executor.kind` | `local`（在昇腾机器上直接运行）或 `ssh`（本机分析、远端执行）。 |
| `executor.ssh.password_env` | 可选：纯密码 SSH 的环境变量名；密码不写进目标文件。需要安装 `paramiko`。 |
| `container` | 可选：宿主机上创建/复用容器，随后通过密码 SSH 在容器内部署、编译和验证。命令均由你提供。 |

完整的字段和默认值见 [rsi_ascend/config.py](rsi_ascend/config.py) 中的 `DEFAULTS`，
带注释的模板见 [examples/target.example.yaml](examples/target.example.yaml)。

## 一次会话的流程

```
PRELUDE      探测主机与版本，查询知识库，测出厂基线（含精度），采集 profiling，找出内核热点
   │
ENABLEMENT   仅当出厂配置跑不起来时进入：agent 提最小的可运行配置（最多 3 次）
   │
FRAMEWORK    agent 迭代提出实验：服务参数 / 量化 / 投机解码 / 源码补丁
   │         每个实验由协调器起服、压测、判定：KEEP（接受）、STACK（随堆栈保留待验证）、REVERT（回滚）
   │
KERNEL       以 CANNBot 为算子优化主线：AscendC 走 ops-perf-optimize，Triton 可运行完整
   │         triton-op-generator Phase 0-7 插件（项目级安装、门禁核验、产物回收）；
   │         msAgent 补充 profiling / MFU / 校验，kg-tools 可按需提供只读 API / 错误码检索。
   │         产出的改动进入隔离 worktree，由协调器端到端实测后再决定去留
   │
CYCLE_END    整体验证随堆栈保留的变更；若本周期有收益、还有预算且方向未穷尽，则开启下一个周期
   │
CLOSE        写回知识库，生成 report.md 与 summary.json，清理不再需要的 worktree
```

更详细的设计见 [docs/architecture.md](docs/architecture.md)，算子调优与外部工具集成见
[docs/cannbot-integration.md](docs/cannbot-integration.md)。

## 目录结构

```
rsi_ascend/
  loop.py            协调器：阶段状态机、意图分发、判定后的状态更新
  intents.py         意图信封的解析与结构校验
  policy.py          策略门禁：阶段、杠杆开关、受保护字段、重复配置、时间预算
  measurement.py     协调器掌管的测量与 KEEP / STACK / REVERT 判定规则
  phases.py          阶段退出条件与周期控制（纯函数）
  time_budget.py     阶段时间份额与按预计耗时准入
  update_tiers.py    更新分级（tier-1/2/3）、验证门禁与 SJF 验证排队（纯规划，不执行）
  hot_reload.py      常驻服务的热更新规划与应用（tier-1/2/3、校验、回滚、隔离）
  hotswap.py         被服务进程内的热更新控制服务（能力由引擎集成注册）
  hotswap_engine.py  被服务进程内的命令驱动 bootstrap（能力文档 → 钩子命令）
  hotswap_bootstrap/ 放进服务 PYTHONPATH 的 sitecustomize，按环境变量启动控制服务
  recipe_kb.py       Recipe 知识库（SQLite）
  stack.py           当前生效配置的重放：基线配置 + 已接受的变更
  worktree.py        隔离 git worktree 与补丁安全检查
  kernel_bridge.py   算子委托：CANNBot 完整插件与工作流、msAgent 辅助、可选 kg-tools 检索
  cannbot_triton_bridge.py  完整 triton-op-generator 的项目安装、运行、门禁与代码同步
  cannbot_triton.py    CANNBot 产物核验与最终 Triton 代码安全同步
  agents/            agent 后端：dsh、claude-code、codex、mock
  bench.py server.py accuracy.py profiler.py probe.py   与真实工具对接的适配器（均含 mock 实现）
  reference_gate.py  独立算子契约参考门禁：CPU 契约参考值 + 逐元素比对（不与 eager 做容差比较）
  external_acceptance.py   RSIBench-Infra 任务契约与 verifier 结果的只读验收（list / judge）
  measurement_protocol.py  AutoTuneBench 风格的预注册配对读数、跨运行 CV 上限与评测面隔离检查
  search_baseline.py       无第三方依赖的确定性 PSO 搜索基线（等预算对比）
  ascend_kb.py             昇腾知识参考的校验、检索与渲染（算子自进化 / 评测底座 / 官方工具链）
  knowledge/ascend_kb.json 随包打包的知识包：方法知识 + 来源 + 核验状态
  executor.py        本地 / SSH 执行器，区分本机分析目录与远端执行目录
  remote_worktree.py 本地源码镜像、远端 worktree、补丁应用与双侧回滚
  remote_operator.py 远端算子编译、打包、隔离安装、验证与卸载
  remote_profiler.py 远端 profiling 采集，kernel_details.csv 回本机分析
  prompt.py prompts/ 规划 agent 与专家 agent 的提示词
  report.py cli.py   报告与命令行
  visualize.py       自包含 HTML：指标曲线、阶段时间线、实验明细、热点和日志
skills/rsi-ascend-driver/SKILL.md   给编码 agent 用的操作技能
tests/               离线测试（全部不需要 NPU）
```

## 验证状态

- 离线测试覆盖意图协议、策略门禁、判定规则、阶段迁移、知识库，以及完整的模拟会话
  （含源码补丁、msAgent 技能挂载、算子委托和调优产物保留）。另有远端 worktree、算子安装、
  profiling 回读和协调器级 SSH 集成测试。运行：`uv run pytest`。
- **已完成一次真实 A3 部署验证**：Qwen3.8-Flash-Next W4A8、vLLM-Ascend 0.32.0rc1、文本与多模态推理，以及官方 100 请求性能基线；详见上述部署记录。
- **完整调优闭环仍需真机验证**：远端 worktree、CANNBot、msAgent、自动回滚和 agent CLI 路径主要按源码或文档实现并用模拟组件测试过。第一次自动调优请先跑单周期并核对日志。

本项目代码以 MIT 许可证发布。
