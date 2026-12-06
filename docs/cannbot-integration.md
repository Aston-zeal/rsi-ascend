# 算子调优与 CANNBot / msAgent / kg-tools 集成

**算子层面可以调优。** KERNEL 阶段支持三类落点：

1. vLLM-Ascend 自带的 Triton-Ascend 内核（`vllm_ascend/ops/triton/`）。
2. vLLM-Ascend 的 AscendC / aclnn 自定义算子（`csrc/<op>/`）。
3. 内置 aclnn 算子的调用方式：融合、布局、dtype、图捕获等。内置 CANN 二进制不被原地改写。

独立 AscendC 算子工程也可以先用 cannbot 的 `ops-perf-optimize` 做深度调优，但最终仍需接入
vLLM-Ascend 后通过协调器的端到端复测，才能把收益算到服务堆栈上。

## 闭环位置

```
profiling 找出热点内核（占 NPU 时间 ≥ 5%）
   → 规划 agent 选择一个热点，发出 delegate_kernel
   → 协调器创建隔离 worktree
   → 完整 Triton 插件路径：项目级安装 → orchestrator 执行 Phase 0–7 → 核验最终产物并同步代码
   → 其他路径：准备 CANNBot / msAgent 技能，由专家 agent 完成算子级基线、精度、profiling 与迭代
   → 协调器保存调优产物，检查源码 diff
   → 使用改动后的 worktree 启动 vLLM-Ascend，端到端压测并检查 SLO / 精度
   → KEEP（进入堆栈）或 REVERT（删除 worktree，保留调优证据）
```

算子后端自己报告的加速比只是线索。只有协调器对整个服务的实测结果才决定改动是否保留。

## 后端选择

目标文件中的 `cannbot.kernel_backend` 现在实际承担“算子后端选择”的职责：

| 取值 | 适用对象 | 实现 |
|---|---|---|
| `ops-perf-optimize`（默认，CANNBot 主线） | 独立 AscendC / CANNBot-DSL 算子工程 | 调用 cannbot 的 Python 工作流编排器，并收集其报告与验证产物 |
| `triton-op-generator` | 现有 NPU Triton-Ascend 内核 | **完整 Phase 0–7 插件**：项目级安装、orchestrator 执行、产物门禁核验、最终代码同步 |
| `agent`（技能复用回退） | vLLM-Ascend 内置算子及调用方式 | CANNBot 技能优先，msAgent 提供补充 profiling / MFU / 校验；不冒充完整插件 |
| `mock` | 离线测试 | 写一个标记文件，不调用外部工具 |

## 完整 `triton-op-generator` Phase 0–7 插件

> **场景限制**：完整插件内部也承担调优分析与决策。若要求所有分析都留在 DSH 本机，
> 不能把完整插件直接放到服务器运行；当前它只适合协调器与 agent 也在昇腾本机运行的部署方式。
> “本地分析、远端执行”的完整插件拆分不在当前支持范围内。

`cannbot_triton_bridge.py` 是独立适配器，与技能复用路径分开。每次委托执行以下步骤：

1. 在 `kernel/<attempt>/project` 内运行 `plugins-official/triton-op-generator/init.sh project <provider> <project>`，
   完成项目级插件、技能和知识库准备；不修改全局安装。
2. 写出 `triton_op_generator.config.json` 与单节点工作流，使用 CANNBot 自带的
   `harness/workflow-orchestrator/scripts/orchestrator.py` 启动完整插件，再用 `poll_workflow.py` 获取结果。
3. 以 **Mode C** 输入 `kernel.target_path` 指向的现有 NPU Triton kernel。源文件在运行前后做 SHA256 校验，
   插件运行期间不得修改它。
4. 回收 `triton_ascend_output/op_*/` 下的最终代码、`summary.json`、`report.md`、逐轮 verify / perf 结果和门禁证据。
5. 只有全部条件满足，才把最终 `<op>_generated.py` 同步回 `kernel.target_path`：
   - orchestrator / workflow verdict 通过；
   - `summary.json` 中 `success=true`、`opt_iterations>=1`；
   - 最终 `passed_cases == total_cases > 0`；
   - 恰好一个安全的最终生成文件，且 Python 语法有效；
   - 启用单 launch 时，`output/launch_path.json` 为 `pass_final_shape`，不是 `not_delivered`，且最终 SHA 一致。
6. 协调器随后照常执行 worktree diff 检查和 vLLM-Ascend 端到端复测。

`summary.json` 中的 `target_reached=false` 不等于插件运行失败：它只表示插件内部目标未达成，
最终是否 KEEP 仍由服务级测量决定。Phase 6 会话导出按宿主能力保留；KB 不可用时，Phase 7 按插件规则跳过并记录。

配置示例：

```yaml
executor:
  kind: local                         # 完整插件当前只支持在昇腾机器上本地运行
cannbot:
  root: /opt/cannbot
  skills_root: /opt/cannbot-skills
  provider: opencode                  # opencode | claude | codex
  kernel_backend: triton-op-generator
  install_plugin: true
  skip_dependency_repos: false        # true 时跳过 cannbot-knowledge 克隆，进入 KB 降级模式
  knowledge_root: null                # 可指定已有知识库检出
  plugin_timeout_s: 7200
  metric_mode: speedup                # speedup | mfu
  target_speedup: 1.05
  target_mfu: 60
  target_policy: each_required_case   # geometric_mean | each_required_case
  single_launch_required: false
kernel:
  target_path: vllm_ascend/ops/triton/attention/example.py
```

前置条件：Node.js ≥20、CANN / torch_npu / triton-ascend 环境、可用的 provider CLI、现有目标 kernel。
`delegate_kernel` 的 payload 也可以提供 `target_path` 覆盖目标文件中的值。完整插件运行可能很长，
时间预算会按 `plugin_timeout_s + 一次服务测量` 预估，预算不足时策略门禁会提前拒绝。

## msAgent 辅助技能

msAgent 不取代 CANNBot 主工作流，只补充 msOpProf、MFU、精度与故障分析能力。

配置本地检出：

```yaml
msagent:
  skills_root: /opt/msagent       # gitcode.com/Ascend/msagent，建议 26.2.0 或之后
  skills:
    - ops-performance-tuning
    - msot-msopprof-operator-profiler
  extra_skills: []                # 按需增加 op-mfu-profiler / mssanitizer-basic-usage 等
```

只链接选中的**完整 Skill 目录**（含 `scripts/`、`references/` 等）到 worktree 的
`.agents/skills/`、`.claude/skills/` 和 `.dsh/skills/`，不启动完整 msAgent 工作台。

默认加载 `ops-performance-tuning` 与 `msot-msopprof-operator-profiler` 作为辅助检查项。默认流程要求：

- 已有可运行且精度通过的算子；精度或运行失败时停止性能调优。
- 使用真实 shape / dtype / format 和工程既有正确性容差，禁止用临时 smoke shape 替代目标用例。
- 固定不可变基线、设备、CANN 版本、编译与 benchmark 命令、warmup / repeat。
- 先采集 msOpProf 并判定瓶颈，再选择单变量优化；每轮先跑完整精度，再跑同口径性能。
- 回退负优化和噪声内收益，保留每轮 diff 与失败原因。
- 不启动 `vllm serve`，不安装包、不部署 `.run`、不修改全局 CANN。

MFU、sanitizer 和交互式 debug 技能不默认加载：它们分别需要额外 profiler 集成、插桩构建或设备独占。

## 算子工程的执行命令

在目标文件中明确给出直接算子命令，而不是让专家自行发明基准：

```yaml
framework:
  checkout: /opt/vllm-ascend
kernel:
  build_command: "bash build.sh"               # 在 worktree 内执行
  correctness_command: "python3 tests/test_op.py"
  benchmark_command: "python3 benchmarks/op_bench.py --case target"
  warmup: 3
  repeat: 20
```

这些命令必须是**算子工程级**命令，不能启动服务。若所需命令为 `null`，专家只能只读查阅工程资料并报告缺失输入，
不得构造临时性能数字。服务级性能始终由协调器测量。

## CANNBot 技能与独立工作流

可选配置：

```yaml
cannbot:
  skills_root: /opt/cannbot-skills  # gitcode.com/cann/cannbot-skills
  root: /opt/cannbot                # ops-perf-optimize 和完整 Triton 插件都需要
  provider: opencode                # opencode | claude | codex
  kernel_backend: ops-perf-optimize  # CANNBot 主线；也可选 triton-op-generator / agent
  target_soc: Ascend910B4           # 留空则取主机探测结果
```

`agent` 后端会链接 CANNBot 中与当前算子 DSL 匹配的技能，并以 CANNBot 的流程与门禁为主。
`ops-perf-optimize` 后端则写出
`optimization-request.json` 和最小工作流 YAML，调用 cannbot 的 `orchestrator.py` / `poll_workflow.py`，
再把 worktree 的源码改动交给协调器复测。

## kg-tools：可选的只读知识检索

kg-tools 用于查证昇腾 API 参数、错误码、源码位置和已有经验。它不参与性能判定，也不替代协调器。

```yaml
kg_tools:
  enabled: false                         # 默认不联网
  root: /opt/kg-tools                    # gitcode.com/agent0/kg-tools
  api_key_env: ASCEND_KG_API_KEY         # 只配置变量名，不把 Key 写进目标文件
```

启用后，完整的 `ascend-kg` Skill 目录会链接给专家 agent，但 rsi-ascend 额外限制为：

- 只允许 `/search` 和 `/source` 只读检索；引用结论需保留节点 ID / 来源供复核。
- 禁止自动更新、安装、命令执行包装器和实验性推理引擎。
- 禁止未经审查就执行动态获取的远端 Skill 或代码。
- Key 只从指定环境变量读取，不写入日志或报告；服务不可用时标记“未核实”并继续本地证据流程。
- kg-tools 的实验引擎和 `vllm_ascend` 适配器仅作设计参考，不替代本项目的起服、压测与门禁。

## 产物与补丁隔离

专家把算子证据写入 worktree 内的 `tuning_artifacts/<operator>/`：环境、scope、基线、逐轮结果、
精度证据、diff 与 comparison 报告。协调器在判定前把这些内容复制到 `kernel/<attempt>/`，因此 REVERT 后仍然可查。

`.agents/`、`.claude/`、`.dsh/`、`tuning_artifacts/`、`specialist_done.json` 和 `AGENTS.md` 都是 harness 自有内容，
会被排除在候选源码补丁之外；若外部补丁试图修改这些路径，策略门禁会拒绝。

## 真机验证顺序

当前真实后端尚未在昇腾环境验证。建议按以下顺序联调：

1. 手动跑通算子工程自己的编译、完整精度和 benchmark 命令，记录真实用例与容差。
2. 若使用完整 Triton 插件，先在隔离目录手动完成一次 `init.sh project ...`，确认 provider、知识库和真实 NPU kernel 的 Mode C 流程可用。
3. 单独验证 msAgent 的 `ops-performance-tuning` 在当前 CANN / SoC 上可执行，并确认 `msopprof --help` 的实际能力。
4. 用小模型、单周期运行 rsi-ascend，检查 `events.jsonl` 的 `kernel_task` 和 `judged` 事件，以及 `install.log` / `orchestrator.log` / `poll.log`。
5. 核对 `kernel/<attempt>/tuning_artifacts/` 或服务端测量是否使用相同真实用例；确认回滚后源码和服务均恢复。
6. 如需 kg-tools，再单独启用并验证联网、配额和引用来源。
