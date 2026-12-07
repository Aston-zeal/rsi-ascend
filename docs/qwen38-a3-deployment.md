# Qwen3.8-Flash-Next 在 A3 上的实际部署记录

本文记录 2026-12-07 在远端 Atlas A3 服务器上的真实部署与基线，不是模拟数据。

官方参考：[vLLM-Ascend Qwen3.8-Flash-Next 教程](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen3.8-Flash-Next.html)。

## 部署结果

| 项目 | 实际值 |
|---|---|
| 服务器 | 16 卡 Atlas A3，CANN 9.2.1，驱动 25.5.1 |
| 容器名 | `rsi-qwen38-a3` |
| 镜像 | `quay.nju.edu.cn/ascend/vllm-ascend:v0.32.0rc1-a3` |
| vLLM | 0.32.0 |
| vLLM-Ascend | 0.32.0rc1 |
| 模型 | `Eco-Tech/Qwen3.8-Flash-Next-w4a8` |
| 模型目录 | `/data/rsi-ascend/models/Qwen3.8-Flash-Next-w4a8` |
| 模型大小 | 132,958,540,612 bytes，49 个文件 |
| 校验 | 所有文件大小和 SHA256 均与 ModelScope 元数据一致 |
| 部署方式 | A3 单机 colocated，TP8 / DP1，设备 0–7 |
| 服务端口 | 远端 `127.0.0.1:8088` |
| served model name | `qwen3.8-flash-next` |
| 最大上下文 | 131072 |
| 并发序列 | 8 |
| 验证 | `/v1/models`、文本生成、多模态图文生成均通过 |

启动脚本：[scripts/serve_qwen38_a3.sh](../scripts/serve_qwen38_a3.sh)。

服务容器使用 host 网络、128 GiB shared memory，并挂载 A3 驱动工具、`/etc/hccn.conf`、模型和日志目录。

## 与官方命令的必要偏差

官方示例传入：

```text
--engram-config {"cpu_offload":true,"dp_shared_memory":false}
```

当前 W4A8 checkpoint 的 PLE embedding 为 INT8，而 `v0.32.0rc1` 的 host-offload 实现只接受 BF16，启动会报：

```text
ValueError: Ascend PLE offload requires BF16 weights
```

因此本次移除了 `--engram-config`，使用设备侧 PLE 权重。其余主要官方 A3 参数保持不变。
后续若启用 PLE host offload，需要匹配的 BF16 PLE checkpoint 或支持 INT8 offload 的实现，不能直接复用本次配置。

## 服务管理

在远端服务器执行：

```bash
# 查看容器和服务进程
docker ps --filter name=rsi-qwen38-a3
docker top rsi-qwen38-a3

# 查看服务日志
tail -f /data/rsi-ascend/logs/qwen38-vllm.log

# 检查模型接口
curl --fail http://127.0.0.1:8088/v1/models
```

重启服务前，先停止该容器中旧的 vLLM 进程，避免端口和 NPU 重复占用。容器本身保留为 `sleep infinity`，服务通过 `docker exec` 启动。

## 从本地访问

在本机 SSH 配置中设置服务端别名，并将该别名填入环境变量 `RSI_SSH_ALIAS`。通过 SSH 直连或已有隧道转发服务端口：

```powershell
ssh -N -L 127.0.0.1:18088:127.0.0.1:8088 $env:RSI_SSH_ALIAS
```

然后访问：

```text
http://127.0.0.1:18088/v1/models
```

## 验收

验收脚本：[scripts/verify_qwen38_service.py](../scripts/verify_qwen38_service.py)。

```bash
docker exec rsi-qwen38-a3 python \
  /data/rsi-ascend/scripts/verify_qwen38_service.py \
  --image /data/rsi-ascend/warmup.png \
  --output /data/rsi-ascend/logs/verification.json
```

实际多模态回答正确描述了测试图的蓝色边框、绿色圆形和 `A3 warm-up` 文本。

## 真实性能基线

采用官方第 8.2 节口径：

- 输入 1024 tokens；
- 输出 128 tokens；
- 100 条请求；
- 最大并发 8；
- `--ignore-eos`；
- OpenAI chat endpoint。

| 指标 | 实测值 |
|---|---:|
| 成功请求 | 100 / 100 |
| Benchmark duration | 123.80 s |
| QPS | 0.8078 requests/s |
| Output throughput | 103.39 tokens/s |
| Total token throughput | 972.85 tokens/s |
| TTFT avg | 3354.21 ms |
| TTFT p50 | 921.71 ms |
| TTFT p99 | 33151.04 ms |
| TPOT avg | 50.73 ms |
| TPOT p50 | 52.09 ms |
| TPOT p99 | 73.06 ms |
| MTP acceptance rate | 33.77% |
| MTP acceptance length | 2.01 |

这是单轮基线，不应把单轮波动当成调优收益。后续对比必须复用相同工作负载并重复测量。

## 业务 PD 的精度容器

业务 target 的 GPQA 和 MME 通过无 NPU 的 `rsi-qwen38-eval-shm8g` 容器访问同一 PD 路由。容器使用服务镜像，挂载 `/data/rsi-ascend`，采用 host 网络，创建时指定 `--shm-size 8g`。评测脚本设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，评测容器无需加载 NPU 后端。

首次 MME 运行读取了 2,374 条样本。AISBench 报告需要约 2.2 GB 共享内存，64 MiB 的容器配置导致推理进程触发 SIGBUS。精度脚本对每次运行单独保存产物，只有成功预测数量分别达到 GPQA 198 条和 MME 2,374 条时才读取分数。

## 原有服务处理

本次部署前释放了其他容器占用的 Ascend 设备，保留容器及检查记录。

如需恢复原环境，先停止本服务并确认 NPU 已释放，再用 `docker start` 恢复所需原容器。不要同时启动相互争用同一批 NPU 的服务。
