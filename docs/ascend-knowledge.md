# 昇腾知识参考（算子自进化 / 评测底座 / 官方工具链）

`rsi_ascend/knowledge/ascend_kb.json` 随包打包 18 条昇腾相关的方法知识，`rsi_ascend/ascend_kb.py`
负责校验、检索与渲染，规划 agent 的提示词会自动带上其中与当前阶段相关的部分。

## 收录范围

| 类别 | 条目 |
| --- | --- |
| `operator-self-evolution` 算子层自进化 | CAKE、SAGE、EvoKernel、ForgeKernel、Kernel-Smith（含 survey 里的 KernelSwift 2.0 / Helix 线）、AscendOptimizer、ATRL、AgenticCANN、Kernaut、xlite-perf-optimizer-bundle |
| `evaluation-base` 评测底座 | CANN Bench、NPUKernelBench（AscendKernelGen）、AscendGYM |
| `official-toolchain` 官方工具链 | CANNBot、msAgent、MindIE-Agent、msModeling optix、kg-tools |

每条记录包含：名称、机构、机制摘要、**在 rsi-ascend 里怎么用**、适用阶段与杠杆、可获得性、
来源链接（含是否已核验）、作者自述结果、限制与反证、核验状态。

## 诚实规则

- **只有方法知识**：不 vendored 任何第三方代码、模型、数据集或 Skill。
- **所有数字都是来源作者自述**，本项目没有复现；不得写进会话结论。
- `verification` 记录 `updated`（2026-12-16）当天一手核验过什么；其余一律标为未核验。
- 参考永远不是测量：算子后端自报的加速比仍是假设，是否 KEEP 由协调器端到端实测决定。

### 2026-12-16 一手核验与更正

- 已核验（arXiv 摘要 / 仓库 README / PyPI / 官方博客）：CAKE、SAGE、EvoKernel、ForgeKernel、
  Kernel-Smith、AscendOptimizer、ATRL、AgenticCANN、CANN Bench、NPUKernelBench、AscendGYM、
  CANNBot、msAgent（PyPI 26.2.1）、MindIE-Agent（v0.2.0，535 条四级知识单元）、xlite 博客。
- **更正**：Kernel-Smith（arXiv:2603.28342）的验证范围是 NVIDIA Triton 与 MetaX Maca，
  不是昇腾；昇腾侧的 KernelSwift 2.0 / Helix 来自 survey，Helix 仓库页当天返回 HTTP 403。
- **未核验**：Kernaut（无论文、无仓库，仅会议报道）、msModeling optix（闭源，随 MindStudio/CANN 分发）、
  kg-tools；CANN Bench Season 1 的用户数/提交数等平台数字来自 survey。
- xlite 博客自述 512/512 TTFT +84.8%，并明确说明“这并非严格意义上的性能基准测试”；
  survey 里 512/150 −77% 的数字在当天抓取的博客正文中没有找到。

## 命令行

```bash
rsi-ascend ascend-kb list --category evaluation-base
rsi-ascend ascend-kb search "host-side tiling" --phase KERNEL --limit 3
rsi-ascend ascend-kb show cannbot
```

输出为 JSON；未知 id、未知类别/阶段/杠杆会被拒绝并说明原因。

## 提示词接入

- 系统提示词追加一份目录（每条一行），让规划 agent 知道有哪些参考可用。
- 每轮提示词按当前阶段（阶段没有命中时退回已启用的杠杆）取前 N 条，渲染为
  “what / use / sources” 三行，并显式标注“作者自述、此处未实测”。

```yaml
knowledge:
  ascend:
    enabled: true      # 关掉后提示词里不再出现任何昇腾参考
    max_entries: 4     # 每轮最多展示的条数
```

检索是确定性的：非空查询只保留命中词元的条目，按得分、再按 id 排序；空查询按 id 列出全部。
中文查询按字符二元组匹配，但知识包正文是英文，中文关键词通常只能命中来源名或 id。
