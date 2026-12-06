# 本机分析、远端昇腾执行（SSH）

本文面向 DSH 在本机、vLLM-Ascend 在远端昇腾服务器的使用方式。核心分工是：

- **本机**：规划 agent、调优分析、补丁生成、知识库、实验决策和报告。
- **远端服务器**：应用代码/配置改动、编译、算子打包、隔离安装、profiling 采集、起服和验证。

服务器不负责决定调优方向；它只执行本机协调器下发的任务并返回证据。

## 目录与数据流

```text
本机 session.work_dir
  ├── state.json / events.jsonl / report.md
  ├── remote-mirror/            # 远端源码的本地镜像，供 agent 阅读与修改
  ├── local-worktrees/          # 本机分析用 worktree
  └── measurements/             # 本机保存的分析与测量摘要

远端 executor.ssh.remote_work_dir
  ├── worktrees/                # 实际用于部署的远端源码 worktree
  ├── measurements/             # 服务日志、压测 JSON、profiling 原始产物
  ├── operator-env/<attempt>/    # 隔离的算子包安装目录
  └── .rsi-ascend/jobs/          # 后台任务 PID、退出码和日志
```

本机 agent 在本地镜像的 worktree 中修改代码，协调器提取 git diff，经 SSH 在远端新 worktree 上执行
`git apply --check` 和 `git apply`。服务端的 `PYTHONPATH` 指向**远端** worktree，而不是本机路径。

## 目标文件

```yaml
session:
  name: remote-serving
  work_dir: ./runs/remote-serving       # 本机目录
  budget_minutes: 360
  max_cycles: 1

model:
  path: /models/Qwen3-8B               # 远端模型路径
  precision: bf16
  tensor_parallel: 1

framework:
  name: vllm-ascend
  checkout: /opt/vllm-ascend            # 远端 git 源码目录

executor:
  kind: ssh
  ssh:
    host: ascend-server.example.com
    user: ascend
    port: 22
    key: C:/Users/you/.ssh/id_ed25519   # 本机私钥
    remote_work_dir: /work/rsi-execution

agent:
  backend: dsh                          # 本机规划 agent，也可 claude-code / codex

profile:
  enabled: true
  kind: torch-npu                       # 远端采集，回本机解析 kernel_details.csv

cannbot:
  # 分析留在本机时，算子工作使用本机 agent + CANNBot 技能。
  kernel_backend: agent
  skills_root: /opt/cannbot-skills       # 本机 CANNBot 技能检出，可选
```

`msagent.skills_root` 同样可以指向本机的 msAgent 检出，用于补充 profiling / MFU / 精度分析。

## 密码 SSH 与容器

### 密码登录

宿主机和容器都可以使用纯密码 SSH。目标文件只保存**环境变量名**，不保存密码：

```yaml
executor:
  ssh:
    # 若宿主机也是密码登录，设置 password_env；使用密钥时省略。
    password_env: RSI_HOST_SSH_PASSWORD
    host_key_check: true
```

容器同理使用 `container.ssh.password_env`，默认名称为 `RSI_CONTAINER_SSH_PASSWORD`。

在启动 DSH 或 rsi-ascend CLI 的同一个本机环境中注入密码。Windows PowerShell 示例：

```powershell
$secure = Read-Host "容器 SSH 密码" -AsSecureString
$env:RSI_CONTAINER_SSH_PASSWORD = [System.Net.NetworkCredential]::new("", $secure).Password
```

然后在**这个环境已经准备好的进程中**启动 DSH / CLI；如果 DSH 已经在运行，需要重启 DSH 才能继承新的环境变量。
密码不会写入目标文件、`state.json`、事件日志、插件日志或报告。

安装密码 SSH 依赖：

```bash
pip install ./rsi_ascend-0.2.0-py3-none-any.whl PyYAML paramiko
```

### 容器创建与部署

`container` 配置只调用你提供的命令，不假设 Docker、Podman 或特定镜像：

```yaml
container:
  enabled: true
  name: rsi-vllm
  # 宿主机上执行：创建容器、映射 SSH 端口并准备运行环境。
  create_command: "bash /work/rsi/create_container.sh"
  # 若已有同名容器，返回 0 则复用，跳过创建。
  exists_command: "bash /work/rsi/container_exists.sh rsi-vllm"
  reuse: true
  # 宿主机上执行：等待容器内 sshd / 环境就绪。
  ready_command: "bash /work/rsi/wait_container_ready.sh rsi-vllm"
  start_timeout_s: 300
  # 默认保留容器；只有 auto_remove=true 才执行 cleanup_command。
  auto_remove: false
  cleanup_command: "bash /work/rsi/remove_container.sh rsi-vllm"
  ssh:
    host: null                         # 默认沿用 executor.ssh.host
    port: 2222                         # 容器 SSH 映射端口
    user: root
    password_env: RSI_CONTAINER_SSH_PASSWORD
    host_key_check: false              # 建议生产环境改为 true 并配置 known_hosts
  work_dir: /tmp/rsi-ascend            # 容器内执行目录
```

协调器启动时先在宿主机执行 `exists_command` / `create_command` / `ready_command`，随后连接到容器的 SSH 端口，
再在该容器内执行源码、编译、部署、profiling 和 benchmark。`container.work_dir` 成为容器内的 `remote_work_dir`。

## PD 分离部署：readiness、warm-up 与日志

部署脚本启动 prefill、decode 和 routeserver 后，进程存在不代表可以测量。`VllmServerLauncher` 的顺序固定为：

```text
主服务健康检查 → 所有 PD readiness 端点 → 文本 warm-up → 多模态 warm-up（如启用）
→ 性能 / 精度测试或 profiling → 收集各组件日志
```

配置示例：

```yaml
server:
  launch_timeout_s: 900                 # 全部组件的就绪总预算，覆盖常见 5–10 分钟部署
  readiness:
    - name: prefill
      url: http://127.0.0.1:8000/health
    - name: decode
      url: http://127.0.0.1:8001/health
    - name: routeserver
      url: http://127.0.0.1:8002/health

warmup:
  enabled: true
  requests: 3                            # 文本 warm-up 请求数
  prompt: "Hello, warm up the server."
  multimodal: false                      # 多模态场景改为 true
  multimodal_requests: 1
  multimodal_prompt: "Describe this image briefly."
  image_path: ./examples/warmup.png       # 本机图片，读入后构造 OpenAI image_url 请求
  max_tokens: 16
  path: /v1/chat/completions
  timeout_s: 120

evidence:
  log_paths:                            # 容器内的组件日志路径
    - /work/logs/prefill.log
    - /work/logs/decode.log
    - /work/logs/routeserver.log
  max_bytes_per_log: 1048576             # 每个日志只保留尾部 1 MiB
  required: false                        # true 时缺少日志会使该次测量失败
```

多模态 warm-up 在本机读取图片并构造 OpenAI `messages[].content` 中的 `image_url`（data URL），
再通过远端临时 JSON 文件 + curl 发送，不把 base64 放进命令行或日志。只有全部 warm-up 请求返回 HTTP 200
且响应含非空 `choices`，才允许进入测试。

每次测量在 `measurements/<label>/logs/` 下保存主服务与 PD 组件日志及 `index.json`；
`warmup_complete` 事件会记录 readiness 与 warm-up 计数。

### 部署脚本如何接收调优参数

把你提供的部署脚本配置为容器内 `server.command` 前缀：

```yaml
server:
  command: "bash /work/rsi/deploy_vllm.sh"
```

协调器会在脚本后追加模型路径和 `--name value` 形式的 vLLM 参数。脚本需要接收并转发这些参数；若你的脚本使用固定模型或其他参数格式，
可以在拿到脚本后专门做一层适配，不能让参数静默丢失。

## 远端算子构建、安装与回滚

在 `kernel` 下配置远端执行命令：

```yaml
kernel:
  build_command: "bash build.sh"
  package_command: null                  # 若 build.sh 已生成包，可留空
  package_glob: "build_out/*.run"
  # 默认安装命令：bash <package> --install-path=<install_root>
  # 也可自定义，支持 {package} / {install_root} / {worktree} 占位符。
  install_command: null
  install_root: null                     # 默认 <remote_work_dir>/operator-env/<attempt_id>
  activation_env: {}                     # 安装后默认 ASCEND_CUSTOM_OPP_PATH=<install_root>
  correctness_command: "python3 tests/test_operator.py"
  benchmark_command: "python3 benchmarks/operator_bench.py"
  step_timeout_s: 3600
  allow_global_install: false
  uninstall_command: null
```

执行顺序：

```text
build → package（如配置）→ 发现安装包 → 隔离安装 → correctness → benchmark → 服务级复测
```

任何一步失败，候选都不会进入 KEEP。失败或服务级复测失败时，协调器执行卸载/清理并删除远端 worktree。

默认只有 `kernel`（算子委托）会执行上述编译/安装流水线；普通 `source_patch` 默认只应用源码补丁并做服务级复测。
如果框架源码改动也需要执行这套构建安装命令，显式设置 `kernel.apply_to_source_patch: true`。

**默认不做全局安装。** 隔离目录是默认行为；`allow_global_install: true` 时必须同时提供 `uninstall_command`，
否则配置检查拒绝。Ascend 自定义 `.run` 包的指定目录安装参数和环境变量用法可参考
[昇腾自定义算子开发指南](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/asc-devkit/docs/zh/guide/programming_guide/advanced_programming/aclnn_operator_development/compilation_and_deployment/basic_process.md)。

## 完整 CANNBot 插件的边界

完整 `triton-op-generator` 插件内部包含承担分析和优化决策的 agent。它只能在协调器与 agent 同机运行的模式下使用，
因此**不属于当前“所有分析在本机”的 SSH 场景**。本场景使用本机 agent 加载 CANNBot 技能，远端执行构建和验证。

## 验收与排错

- `events.jsonl` 中的 `judged`、`operator_pipeline`、`profile_captured` 和 `kernel_task` 事件分别记录服务判定、远端流水线、profiling 和算子委托。
- `remote patch application failed`：先检查远端 checkout 是否可写、基线 commit 是否一致、补丁是否能 `git apply --check`。
- `remote operator pipeline failed`：查看本机测量目录下的 `operator-run.json`，其中记录每一步命令、退出码和输出尾部。
- 远端后台任务由 PID、退出码文件和日志文件共同确认；停止操作会终止远端进程组，而不是只断开 SSH。
- 真机首次使用先跑小模型、单周期、少量请求，确认回滚后源码、算子包和服务都恢复。
