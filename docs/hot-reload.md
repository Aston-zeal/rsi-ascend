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
| `tier-2` | 用候选源码替换已加载模块的模块级函数 | 两个 worktree 的差异文件全部落在 `hot_reload.modules` 白名单内；签名、默认值、注解必须一致；只允许函数定义与已导入模块 | 是 |
| `tier-3` | 权重或编译缓存刷新 | 服务注册了可逆的 `refresh_weights` + `restore_weights` | 是 |

任何不满足准入的改动（环境变量变化、未知键、白名单外的文件、隔离中的服务）都会**冷启动**，
并在测量记录里写明原因。

## 引擎侧必须注册什么

控制服务（`rsi_ascend/hotswap.py`）本身不提供任何能力，能力由引擎集成注册：

```python
from rsi_ascend.hotswap import PolicyApplier, serve_from_env

serve_from_env(
    policy=[PolicyApplier("serve_args.max-num-seqs", apply_fn, restore_fn)],
    code_modules=["vllm_ascend.ops.fused_moe"],
    invalidate=lambda modules: clear_kernel_caches(modules),   # Triton / JIT 缓存
    rebuild_graphs=rebuild_aclgraph_pool,                      # 图池重建
    refresh_weights=load_weights_in_place,                     # 就地权重刷新
    restore_weights=restore_previous_weights,
    quiesce=drain_admission,                                   # 排空在途请求
    resume=open_admission,
    identity={"engine": "vllm-ascend", "revision": "..."},
)
```

没有注册的能力一律拒绝；`PolicyApplier` 必须同时提供 `apply`（返回旧值）与 `restore`，
否则回滚不可验证。回滚失败会把服务标记为 **isolated**，之后拒绝一切变更，协调器随即冷启动。

## 在被服务进程里启动

把 `rsi_ascend/hotswap_bootstrap/` 放到服务的 `PYTHONPATH` 上（Python 启动时自动导入
`sitecustomize`），或在 serve 包装脚本里显式调用 `serve_from_env()`。只有设置了
`RSI_HOTSWAP_TOKEN` 才会启动。

| 环境变量 | 含义 |
| --- | --- |
| `RSI_HOTSWAP_TOKEN` | 控制通道令牌；协调器从同名环境变量读取，服务端只把它的 SHA-256 写进 endpoint 文件 |
| `RSI_HOTSWAP_ENDPOINT_FILE` | 服务把回环地址写到这个文件（执行主机上的路径） |
| `RSI_HOTSWAP_MODULES` | 逗号分隔的模块白名单（也可用 `serve_from_env(code_modules=...)` 覆盖） |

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

## 协调器行为

- 配置完全相同的候选：直接复用常驻服务（`kind: reuse`）。
- 命中 `tier-1` / `tier-2`：先（按需）quiesce，再 apply，再 resume，然后 `verify`；
  校验通过才把常驻配置更新为候选配置。证据写进 `MeasurementRecord.hot_reload`
  （档位、实测秒数、generation、收据）。
- apply 被拒、通道不可达、校验不一致：回退到冷启动，并在记录里写明原因。
- 测量过程中出错：丢弃常驻服务（不带着未知状态继续）。
- 会话结束时由 `launcher.stop_all()` 统一停止。

## 边界与诚实规则

- 能力全部来自引擎注册：没有注册就没有热更新，协调器不会假装有。
- `tier-2` 只替换模块级函数，并且会同步更新其他已加载模块里指向旧函数的别名；
  对象内部持有的旧引用不会被更新，因此必须先 quiesce 并按需重建图池。
- 候选源码里出现装饰器、闭包函数、冷导入、模块级赋值/类定义都会被拒绝。
- 服务从不重启进程，也从不声称设备结果：是否 KEEP 仍由协调器端到端实测决定。
- 这条路径**没有**在昇腾真机上验证过；启用前请先在隔离环境用单周期跑通并核对
  `events.jsonl`、测量记录里的 `hot_reload` 字段和回滚行为。
