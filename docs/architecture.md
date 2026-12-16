# 架构说明

本文说明 rsi-ascend 的设计：各部分的职责、关键规则，以及它们与 Hyperloom、GEAK、CANNBot 的对应关系。

## 1. 两种 agent，一个协调器

| 角色 | 做什么 | 权限 | 实现 |
|---|---|---|---|
| **规划 agent**（planner） | 每轮读一份由状态生成的提示词，回复一个 JSON 意图信封 | 只读，没有工具 | `agents/base.py` 的 `run_turn`；dsh 以只读模式无头运行 |
| **专家 agent**（specialist） | 在隔离的 git worktree 里修改源码或优化算子，返回改动 | 只能写自己的 worktree | `run_task`；改动以 git diff 的形式交给协调器 |
| **协调器**（coordinator） | 运行阶段状态机，执行意图，启动服务、压测、判定，写状态与报告 | 唯一能写会话状态和调用压测的一方 | `loop.py` |

规划 agent 的自由文本一律忽略。它的回复里只有 `{"intents": [...]}` 这一个对象会生效，
解析时会取**最后一个**合法的信封（规划 agent 常先引用示例再作答）。

## 2. 阶段状态机

| 阶段 | 进入条件 | 退出条件（满足其一） |
|---|---|---|
| PRELUDE | 会话开始 | 出厂基线测出主指标 → FRAMEWORK；否则 → ENABLEMENT |
| ENABLEMENT | 出厂配置无法得到有效测量 | 得到可运行配置 → FRAMEWORK；连续 3 次失败、规划器要求结束或连续无有效回复 → CLOSE |
| FRAMEWORK | 基线已确立 | 规划器发 `finish`；启用的框架层杠杆全部“干涸”；本阶段时间用完；会话预算不足以再做一次测量；规划后端连续失败 → KERNEL / SWEEP / CYCLE_END |
| KERNEL | 存在达到阈值的内核热点，且有足够预算 | 一次算子委托结束；规划器发 `finish`；时间用完 → SWEEP / CYCLE_END |
| SWEEP | 目标文件启用了多工况验证 | 各工况测完 → CYCLE_END |
| CYCLE_END | 上述阶段结束 | 满足开新周期的条件 → FRAMEWORK（周期 +1）；否则 → CLOSE |
| CLOSE | 不再开新周期 | 写知识库、报告，清理 worktree |

**“干涸”**：某一层杠杆连续 5 次实测都没有产生 KEEP，就认为这一层暂时没有值得做的实验
（`phases.dry_rounds`）。在框架层，可用的层是服务参数、量化、投机解码，以及配置了源码目录时的源码补丁。

**开启新周期的条件**（全部满足）：本周期收益高于衰减门槛（第 n 周期为 `0.1 + 0.9/n` %）；
未达到最大周期数；规划器没有要求结束；并非所有方向都干涸；无收益周期数未超限；
剩余时间不少于 `min(3 小时, 预算的 15%)`。新周期从框架层重新开始，并重新采集 profiling。

**`finish` 只对发出它的阶段有效**：框架层的 `finish` 不会跳过算子阶段。

## 3. 意图协议

| 意图 | 载荷 | 协调器的动作 |
|---|---|---|
| `explore_config` | `set_args` / `remove_args`、`set_additional` / `remove_additional`、`set_env` / `unset_env` | 在当前堆栈上应用，得到候选配置并测量 |
| `patch_source` | `instruction`、`files_hint` | 创建 worktree，派专家 agent 修改，检查 diff，用 `PYTHONPATH` 指向 worktree 起服测量 |
| `delegate_kernel` | `kernel`、`backend`、`evidence` | 创建 worktree，委托算子后端，按源码补丁同样的方式测量（仅 KERNEL 阶段） |
| `profile` | 无 | 采集当前堆栈的 profiling，返回内核热点 |
| `rebaseline` | 无 | 重新测量当前堆栈，偏差超过 25% 时告警 |
| `remember` | `notes` | 替换规划器的笔记，显示在后续每一轮，会话结束时写入知识库 |
| `finish` | `reason` | 请求结束当前阶段 |

每个 `explore_config` 意图只能触及一类杠杆（服务参数、量化或投机解码），这样每一项改动都能被单独归因。

## 4. 策略门禁

意图在执行前依次通过以下检查。被拒绝的意图会记录为一次尝试，并作为观察结果反馈给规划器，
其中写明规则名、原因和一句提示。

| 规则 | 含义 |
|---|---|
| `schema_invalid` | 载荷的形状不对（类型错误、空改动等） |
| `unknown_intent_type` | 不是已知的意图类型 |
| `phase_incompatible` | 当前阶段不接受这种意图 |
| `atomic_required` | 一个意图同时触及多类杠杆 |
| `protected_field` | 试图修改模型、分词器、端口、主机或 API key |
| `denylisted` / `not_allowlisted` | 目标文件明确禁止或未允许的参数 |
| `lever_disabled` | 目标文件关闭了这一层杠杆 |
| `path_outside_session` | 补丁提示的路径在会话目录之外 |
| `duplicate_config` | 得到的堆栈配置与之前某次实验完全相同（提示那次的编号和结果） |
| `time_budget` / `phase_time_budget` | 按预计耗时，这次实验放不进剩余的会话或阶段时间 |
| `lever_unavailable` | 没有配置源码目录，源码补丁或算子优化无法进行 |

专家 agent 返回的 diff 还要经过安全检查（`worktree.patch_problems`）：不能含绝对路径或 `..`、
不能是二进制、不能创建符号链接或子模块、不能改动仓库元数据、默认须落在允许的路径之内。

## 5. 测量与判定

一次测量由协调器完成：起服并等待健康检查 → 1 轮预热（丢弃）→ N 轮压测取中位数 → SLO 检查 →
（按需）精度评估 → 关闭服务。起服失败、压测失败都记录在测量结果里，不抛异常。

判定规则（`measurement.decide`），参考值是**当前已验证堆栈**的指标：

1. 测量失败 → REVERT。
2. 违反 SLO → REVERT。
3. 启用了精度门禁且这次改动需要精度证据：没有测到精度，或相对**会话真实基线**下降超过容差 → REVERT。
4. 收益低于 `-噪声带`（默认 −3%）→ REVERT。
5. 收益高于门槛（第 n 周期 `0.1 + 0.9/n` %）：
   - 若收益仍在噪声带内，要求候选的每一轮都好于参考的最好一轮（区间“干净分离”），否则记为 STACK；
   - 若收益大得不可信（超过 50%），协调器会独立再测一次，两次都超过门槛才接受。
6. 其余落在噪声带内的非回退结果 → STACK。

三种结果：

- **KEEP**：变更进入堆栈，成为新的已验证基线。
- **STACK**：变更随堆栈保留，但不更新已验证指标；最多同时保留 2 个。周期结束时整体验证一次：
  达到门槛则全部转为 KEEP，否则全部回滚。
- **REVERT**：不进入堆栈；若是源码或算子改动，对应的 worktree 会被删除。

## 6. 时间预算

总预算按份额分给各阶段（默认：PRELUDE 5%、FRAMEWORK 45%、KERNEL 35%、SWEEP 5%、CLOSE 5%）。
进入某个阶段时，该阶段的时间 = 剩余会话时间 × 本阶段份额 ÷（本阶段及其后各阶段的份额之和）。
每个意图都按预计耗时准入：预计耗时取“目录估算”与“实测单轮耗时”中的较大者，
放不进剩余时间（扣除 CLOSE 的预留）的意图会被拒绝。测量耗时是实测得到的，所以预算会越用越准。

## 7. 堆栈与配置重放

堆栈不整体保存，而是由“出厂配置 + 已接受的变更”按顺序重放得到（`stack.stack_config_at`）。
配置类变更重放为参数、插件选项和环境变量的合并；源码和算子变更重放为 `PYTHONPATH` 指向其 worktree。
每个堆栈配置有一个指纹，用于识别重复实验和写入知识库。

## 8. Recipe 知识库

每条记录对应一个七元组身份：模型、硬件、框架、模型类型、网络结构、框架版本、精度。
查找按置信度逐级放宽：完全匹配 1.0；忽略精度 0.95；忽略硬件 0.85；忽略框架版本 0.72；
两者都忽略 0.6。命中且置信度不低于阈值、并带有已验证配置的记录，会在 PRELUDE 阶段被当作第一个实验重放并重新实测。
会话结束时写回：KEEP 的收益记为“有效”，REVERT 记为“失败”，运行错误记为“坑”，规划器笔记记为“待解问题”；
只有本会话的最佳指标不低于已有记录时，才覆盖记录里的最佳配置。

## 9. 会话产物

```
<work_dir>/
  state.json            会话状态（唯一事实来源）
  events.jsonl          协调器的追加式事件日志
  report.md             给人看的报告（中文）
  summary.json          给程序看的摘要
  measurements/<label>/ 每次测量的输出目录（压测结果、服务日志）
  worktrees/<attempt>/  源码补丁与算子改动用的隔离 worktree
  kernel/<attempt>/     算子委托的工作目录与产物
  recipe_kb.sqlite3     知识库（默认位置）
```

## 10. 与参照项目的对应关系

| 本项目 | 来源 | 说明 |
|---|---|---|
| 状态文件为唯一事实来源、每轮重建提示词 | Hyperloom | 简化到约 30 个字段 |
| 类型化意图信封、自由文本不执行 | Hyperloom | 意图类型按 vLLM-Ascend 的调优面重新设计 |
| 拒绝时写明规则与提示 | Hyperloom | 规则集重新实现 |
| 协调器掌管测量、agent 自报数字不作数 | Hyperloom、GEAK | 一致 |
| 衰减的接受门槛、按层检测“干涸” | Hyperloom | 门槛公式相同 |
| 周期边界、新周期重新 profiling | Hyperloom | 一致 |
| 分层查找的 Recipe 知识库、只在其为最佳时覆盖 | Hyperloom | 放宽顺序略有不同 |
| 阶段时间份额、按预计耗时准入 | Hyperloom | 一致 |
| 轮次区间“干净分离”判据、不可信收益先复核 | GEAK | 简化为一次独立复测 |
| 三个判定档：接受 / 随堆栈保留 / 回滚 | GEAK | 周期结束时整体验证 |
| 内核热点按耗时占比 × 可信加速比排序 | GEAK | 固定假设内核可提速 1.3 倍 |
| 算子优化的工作流与知识 | CANNBot 为主、msAgent 为辅 | CANNBot 提供主工作流和门禁；msAgent 补充 msOpProf、MFU 与精度校验 |
| 昇腾 API / 错误码 / 已有经验检索 | kg-tools | 可选、默认关闭；只允许 `/search` 与 `/source`，禁止自动更新和远端执行 |

## 11. 已知限制

- 阶段“干涸”的判定比 Hyperloom 粗略（只数连续未 KEEP 的次数）。
- STACK 变更在周期结束时只做一次整体验证，无法把收益归因到其中某一项。
- 多工况验证（SWEEP）默认关闭，只支持覆盖工作负载参数。
- 完整 `triton-op-generator` Phase 0-7 插件只支持本地执行，且要求 `cannbot.root`、`kernel.target_path` 和现有 NPU kernel；独立 AscendC 算子工程可通过 cannbot 编排器运行，但最终仍需在 vLLM-Ascend 中端到端复测。
- kg-tools 的实验性推理引擎不替代本项目的协调器；当前仅作为专家 agent 的可选只读检索来源。
- 报告中的原因说明是协调器输出的英文原文，未做本地化。

## 12. 更新分级与验证排队（规划层）

`update_tiers.py` 是一个纯规划模块：不读文件、不起进程、不碰设备。它回答两个问题。

**这次改动属于哪一档、需要哪一道验证门禁**（`classify_update`）：

| 档位 | 改动种类 | 名义刷新耗时 | 验证门禁 |
|---|---|---|---|
| `tier-1` | `config`（服务参数、插件选项、环境变量） | 1 s | 逐位一致 `bitwise` |
| `tier-2` | `source`（源码补丁）、`operator`（算子/内核改动） | 10 s | `bitwise`，精度敏感时 `independent_reference` |
| `tier-3` | `weights`、`compiled_cache` | 30 s | `bitwise`，精度敏感时 `independent_reference` |

`config` 属于 host/调度/路由类改动，不允许声明为精度敏感，必须保持逐位一致。
精度敏感的源码、算子或权重改动走独立算子契约参考门禁，而不是与 eager 结果做固定容差比较。

**待验证任务怎么排**（`SJFValidationScheduler`）：按预计耗时最短优先，
有效优先级为 `max(0, 预计耗时 − 老化速率 × 已等待秒数)`；并列时先比提交时间，再比提交顺序。
线性老化让长任务最终归零，被饿住的任务按最老优先出队。估计值由调用方提供
（例如 `time_budget.Budget.expected_cost_s`），调度器自己从不读设备或计时。

边界要说清楚：

- 名义刷新耗时来自 RedRSI-Serve（arXiv:2612.18163）的自述，是规划估算，
  **不是**本项目的实测值。
- 分类本身按冷启动记录 `requires_service_restart=True`；真正不重启的应用由
  [分级热更新](hot-reload.md) 负责：默认关闭，需要进程内控制服务和引擎侧能力注册，
  真机行为尚未验证。
- 协调器尚未接入这个队列；它是给调用方使用的规划原语，接入前不改变任何判定规则。

## 13. 独立算子契约参考门禁

聚合指标门挡不住错误算子：Armil（arXiv:2612.11567）报告过“错误棘轮”——错误 kernel 在 3 代内被锁进基线，
正确修复因为只有 0.96× 被拒，最终验证 loss 恶化 9.1–9.5%。因此 W4A8/W8A8 算子改动的参考值
应由算子契约独立计算，而不是与 eager 结果做固定容差比较。

`reference_gate.py` 实现了 routed W8A8 expert 这一条契约的 CPU 参考与逐元素比对：

- 输入是 int8 激活（每 token 一个 scale）与 int8 权重（每输出通道一个 scale），乘加用 Python 整数；
- gate / up 分别投影后做 SwiGLU；hidden 按 token 重新量化到对称 int8（`round`，ties to even，
  scale 为 `max|hidden| / 127`）；down 反量化后按给定路由概率加权合并；路由决策是输入；
- 被 mask 的 token 返回全零，且不计入任何专家的 token 数。

不包含：共享专家、router logits、通信、昇腾权重打包、设备舍入/一致性与性能。
把生产张量映射到这条契约之前，先核对实际服务的量化方案。

```bash
rsi-ascend check-operator-reference \
  --case examples/w8a8_reference_case.json \
  --result candidate.json [--out report.json]
```

候选结果必须包含 `outputs`（每 token 一行）、`tokens_per_expert`（每专家一个整数）和
`input_sha256`（对解析后的 case 做规范化 JSON 的 SHA-256）。检查要求形状与计数精确、数值有限、
并用 `math.isclose`（绝对与相对容差默认 1e-6）逐元素一致；通过时退出码为 0 并给出最大绝对误差，
失败时退出码为 1 并指出第一处不一致。它不做设备或性能判断，也不改变协调器的判定规则：
协调器目前不会自动调用它，可以把它配置成 `kernel.correctness_command` 之类的调用方命令。

## 14. 外部验收、测量协议与搜索基线

这一节的三块都是纯 CPU 模块：不起服务、不读设备、不联网，也不会把任何结果变成会话的 KEEP。

**外部验收**（`external_acceptance.py`）：只读适配 [RSIBench-Infra](https://github.com/GenSI-THUAIR/RSIBench-Infra)。
它读取本地克隆里 `tasks/<task>/task.yaml` 的任务身份、硬件声明与标定基线，并按套件自己的规则判定
保留的 `reward.json`：

```bash
rsi-ascend external-acceptance list --root <clone>
rsi-ascend external-acceptance judge --root <clone> \
  --task rsibench/<task> --result <reward.json> [--compliance passed|failed|missing]
```

- `PASS` 需要：reward 有限且为正、没有 hard failure、正确性/精度/部署没有被判失败、
  合规判定显式通过、`sol_score` 有效且为正；
- 门禁失败时 `performance_score` 可以为正而 `reward`、`sol_score` 为 0，这种情况判 `FAIL`；
- 合规判定缺失或未配置、reward 缺失、`sol_score` 未定义，一律 `INCONCLUSIVE`，不算通过。

任务执行仍然走套件自己的 Harbor/Modal 流程；读取 `task.yaml` 需要 PyYAML，缺失时由加载器报错。

**测量协议**（`measurement_protocol.py`）：按 AutoTuneBench（arXiv:2609.18123）的纪律约束读数——
预注册协议摘要（规范化 JSON 的 SHA-256）、基线与候选使用同一组配对种子、
跨运行变异系数不超过调用方冻结的 `max_cv`、评测路径不得落在 agent 可写面之内。
`assess_readings` 的 `PASS` 只表示“这次测量在协议下有效”，与候选是否真的更快无关；
缺失读数或噪声超限是 `INCONCLUSIVE`，重复、未配对或协议漂移的读数是 `FAIL`。
模块里不写死任何数值门槛。

**搜索基线**（`search_baseline.py`）：InferenceBench（arXiv:2607.20468）显示同预算下 agent 会输给简单超参搜索。
这里提供一个只依赖标准库、按种子可复现的 PSO 基线，支持连续、整数与类别混合的搜索空间，
`budget` 统计的是目标函数调用次数。要和 agent 会话对比，就用同一份冻结协议和同一个 `budget`。

## 15. 昇腾知识参考

`knowledge/ascend_kb.json` 随包打包 18 条昇腾方法知识：算子层自进化（CAKE、SAGE、EvoKernel、
ForgeKernel、Kernel-Smith、AscendOptimizer、ATRL、AgenticCANN、Kernaut、xlite-perf-optimizer-bundle）、
评测底座（CANN Bench、NPUKernelBench、AscendGYM）与官方工具链（CANNBot、msAgent、MindIE-Agent、
msModeling optix、kg-tools）。`ascend_kb.py` 负责校验、检索与渲染，详见
[昇腾知识参考](ascend-knowledge.md)。

- **只有方法知识**：不 vendored 任何第三方代码、模型、数据集或 Skill。
- **所有数字都是来源作者自述**，本项目没有复现；`verification` 记录当天一手核验过什么。
- 规划 agent 的系统提示词带一份目录，每轮提示词按阶段（阶段无命中时退回已启用杠杆）取前 N 条；
  `knowledge.ascend.enabled` / `knowledge.ascend.max_entries` 控制是否展示与条数。
- 参考永远不是测量：是否 KEEP 仍由协调器端到端实测决定。
