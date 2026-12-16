# 分级热更新（resident service + tier-1/2/3）

rsi-ascend 现在可以在**不重启服务**的情况下应用一部分候选改动：协调器保留一个常驻服务，
通过进程内控制通道按三档协议应用变更，然后再照常预热、压测、判定。默认关闭。

> 验证状态：协议、准入规则、回滚与隔离都有离线测试；**真机行为未验证**。
> 1 s / 10 s / 30 s 仍是 RedRSI-Serve 的规划估算，不是本项目实测；
> 每次激活的实测秒数记录在测量证据的 `hot_reload.seconds` 里。

## 三档协议

| 档位 | 做什么 | 准入条件 | 需要先 quiesce |
| --- | --- | --- | --- |
| `tier-1` | 刷新已注册策略键的值 | 每个变更叶子键都在服务声明的 `policy_keys` 里；环境变量与被删除的键不算 | 否 |
| `tier-2` | 用候选源码替换已加载模块的模块级函数 | 两个 worktree 的差异文件全部落在 `hot_reload.modules` 白名单内；签名、默认值、注解必须一致；只允许函数定义、模块 docstring 与已导入模块 | 是 |
| `tier-3` | 权重或编译缓存刷新 | 服务注册了可逆的 `refresh_weights` + `restore_weights` | 是 |

任何不满足准入的改动（环境变量变化、未知键、白名单外的文件、隔离中的服务）都会**冷启动**，
并在测量记录里写明原因。

## 引擎侧 bootstrap（命令驱动）

`rsi_ascend/hotswap_engine.py` 在被服务进程里读取一份能力文档，把每个钩子注册成**命令行**：
JSON 从 stdin 进、JSON 从 stdout 出，非零退出、超时或输出不是 JSON 都算失败。
引擎知识留在运维自己的脚本里，rsi-ascend 本身不碰 vLLM-Ascend 内部对象。
argv 里的 `{python}` 会被替换成当前解释器，命令在能力文档所在目录执行。

```json
{
  "timeout_s": 30,
  "identity": {"engine": "vllm-ascend"},
  "policy": [
    {"key": "serve_args.max-num-seqs",
     "apply_command": ["{python}", "hooks.py", "apply-policy"],
     "restore_command": ["{python}", "hooks.py", "restore-policy"]}
  ],
  "code_modules": ["vllm_ascend.ops.fused_moe"],
  "invalidate_command": ["{python}", "hooks.py", "invalidate"],
  "rebuild_graphs_command": ["{python}", "hooks.py", "rebuild-graphs"],
  "quiesce_command": ["{python}", "hooks.py", "quiesce"],
  "resume_command": ["{python}", "hooks.py", "resume"],
  "refresh_weights_command": ["{python}", "hooks.py", "refresh-weights"],
  "restore_weights_command": ["{python}", "hooks.py", "restore-weights"]
}
```

钩子协议：

| 钩子 | stdin | stdout |
| --- | --- | --- |
| `apply_command` | `{"key", "value"}` | `{"previous": ...}`（必须给出旧值） |
| `restore_command` | `{"key", "value"}`（旧值） | 任意 JSON |
| `invalidate_command` | `{"modules": [...]}` | 任意 JSON |
| `rebuild_graphs_command` / `quiesce_command` / `resume_command` | `{}` | 任意 JSON |
| `refresh_weights_command` | tier-3 请求 | 收据 JSON |
| `restore_weights_command` | 该次激活（request + receipt） | 任意 JSON |

没有注册的能力一律拒绝；`policy` 必须同时给 apply 与 restore，否则回滚不可验证。
回滚失败会把服务标记为 **isolated**，之后拒绝一切变更，协调器随即冷启动。
权重钩子必须成对注册，缺一个整份文档被拒。

## 在被服务进程里启动

把 `rsi_ascend/hotswap_bootstrap/` 放到服务的 `PYTHONPATH` 上（Python 启动时自动导入
`sitecustomize`），或在 serve 包装脚本里显式调用 `serve_from_env()`。只有设置了
`RSI_HOTSWAP_TOKEN` 才会启动。

| 环境变量 | 含义 |
| --- | --- |
| `RSI_HOTSWAP_TOKEN` | 控制通道令牌；协调器从同名环境变量读取，服务端只把它的 SHA-256 写进 endpoint 文件 |
| `RSI_HOTSWAP_ENDPOINT_FILE` | 服务把回环地址写到这个文件（执行主机上的路径） |
| `RSI_HOTSWAP_MODULES` | 没有能力文档时使用的模块白名单 |
| `RSI_HOTSWAP_CAPABILITIES` | 能力文档路径；设置后按上表注册钩子 |

令牌放在请求体而不是 HTTP 头里：SSH 执行器用临时文件 + `curl --data-binary @file` 发送，
令牌不会出现在远端进程参数里。

## 目标文件

```yaml
hot_reload:
  enabled: true
  endpoint_file: /var/run/rsi/hotswap.json   # 执行主机上的路径
  token_env: RSI_HOTSWAP_TOKEN
  modules:
    - vllm_ascend.ops.fused_moe
  rebuild_graphs: true
  timeout_s: 120
```

`enabled: true` 时，`VllmServerLauncher` 会把令牌、endpoint 文件路径和模块白名单注入服务进程环境。
被服务进程必须能 `import rsi_ascend`：真实部署把它装进服务环境；离线示例用 `PYTHONPATH: .`
（协调器用 PATH 里的 `python` 起服务，不一定是被服务环境的解释器）。

## 协调器行为

- 配置完全相同的候选：直接复用常驻服务（`kind: reuse`）。
- 命中 `tier-1` / `tier-2`：先（按需）quiesce，再 apply，再 resume，然后 `verify`；
  校验通过才把常驻配置更新为候选配置。证据写进 `MeasurementRecord.hot_reload`
  （档位、实测秒数、generation、收据），并出现在 `events.jsonl` 的 `measured` 事件里。
- apply 被拒、通道不可达、校验不一致：回退到冷启动，并在记录里写明原因。
- 测量过程中出错：丢弃常驻服务（不带着未知状态继续）。
- 会话结束时由 `launcher.stop_all()` 统一停止。

## 隔离环境验证（离线可跑）

`examples/hot_reload/` 里的 `fake_engine.py` 是一个真实进程：OpenAI 兼容的 chat 端点（供健康检查与预热）、
一个受令牌保护的 admin API（钩子通过它改策略、排空/恢复准入、清缓存、重建图池、刷新权重），
以及一个可被 tier-2 替换的模块 `fake_engine_ops.py`。

```bash
# 1) 协议级验证：常驻复用、tier-1、显式回滚、被拒激活的回滚、tier-2 代码替换与回滚、冷启动回退
uv run --no-sync python examples/hot_reload/validate_offline.py

# 2) 单周期会话：核对 events.jsonl 与测量记录里的 hot_reload 字段
export RSI_HOTSWAP_TOKEN=offline-session-token
uv run --no-sync rsi-ascend run --target examples/hot_reload/target.offline.yaml --fresh
```

在 Windows + uv venv 上实测（2026-12-16）：

- `validate_offline.py` 8 项检查全部通过：tier-1 激活实测 0.319 s 且 `verify` 通过；
  显式回滚把策略恢复原值；两个键的激活在第二个键被引擎拒绝后把第一个键也回滚，generation 不变、服务未隔离；
  tier-2 把服务输出从 `scaled=10` 改成 `scaled=25`，事件里出现 `quiesce / invalidate / rebuild_graphs / resume`；
  tier-2 回滚后输出恢复；环境变量变更与未注册键都判冷启动；相同配置判 `reuse`。
- 单周期会话 `hot-reload-offline`：`baseline` 冷启动；`c1-001` 命中 **tier-1**（0.283 s，generation 1，常驻复用）；
  `c1-002` 因引擎拒绝 `enforce-eager` 而 **apply 被拒 → 回滚 → 冷启动**；
  `c1-003` 因环境变量变更 **冷启动**；`stack-validation` 判 **reuse**。

这些验证的是接线（令牌注入、endpoint 发现、quiesce/apply/verify/resume、常驻复用、证据与回滚），
**不是**昇腾设备行为。

## 边界与诚实规则

- 能力全部来自引擎注册：没有注册就没有热更新，协调器不会假装有。
- `tier-2` 只替换模块级函数，并且会同步更新其他已加载模块里指向旧函数的别名；
  对象内部持有的旧引用不会被更新，因此必须先 quiesce 并按需重建图池。
- 候选源码里出现装饰器、闭包函数、冷导入、模块级赋值/类定义都会被拒绝。
- 服务从不重启进程，也从不声称设备结果：是否 KEEP 仍由协调器端到端实测决定。
- 这条路径**没有**在昇腾真机上验证过；启用前请先在隔离环境用单周期跑通并核对
  `events.jsonl`、测量记录里的 `hot_reload` 字段和回滚行为。
