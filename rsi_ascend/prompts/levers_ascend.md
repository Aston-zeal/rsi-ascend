# vLLM-Ascend optimization levers

A reference for the planner. Every item must still be measured on the target
stack; the defaults and availability depend on the vLLM-Ascend and CANN
versions. Items marked *(unconfirmed)* come from preview documentation and
may not work on every release.

## 1. Graph mode and compilation (usually the largest lever)

| Knob | Values | Notes |
|---|---|---|
| `--enforce-eager` | flag | Disables graphs. Fastest startup, slowest steady state. Useful only as a diagnostic. |
| `--compilation-config` `cudagraph_mode` | `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, `FULL_AND_PIECEWISE` | ACLGraph (NPUGraph) is the default. `PIECEWISE` keeps prefix caching available. |
| `additional-config` → `ascend_compilation_config` | `enable_npugraph_ex`, `enable_static_kernel`, `enable_super_kernel`, `fuse_norm_quant`, `fuse_qknorm_rope`, `fuse_muls_add` | Npugraph_ex FX fusion replaces torch.compile's inductor on Ascend. Static kernel and Super Kernel are off by default. |

`TASK_QUEUE_ENABLE=2` is not compatible with ACLGraph: use `0` or `1` when graphs are enabled.

## 2. Batch and memory

| Knob | Notes |
|---|---|
| `--max-num-seqs` | Concurrent sequences per step. Higher raises throughput until the SLO breaks. |
| `--max-num-batched-tokens` | Tokens per prefill step (chunked prefill size). |
| `--gpu-memory-utilization` | Fraction of NPU memory vLLM may use. Raise it to grow the KV cache; leave room for graph capture. |
| `--enable-prefix-caching` | Helps when requests share a prefix (see the workload's prefix length). |
| `additional-config` → `enable_kv_nz`, `enable_transpose_kv_cache_by_block` | KV cache layouts. |
| env `PYTORCH_NPU_ALLOC_CONF` | `max_split_size_mb:250` or `expandable_segments:True` reduce fragmentation. |

## 3. Parallelism (multi-NPU)

`--tensor-parallel-size`, `--data-parallel-size`, `--enable-expert-parallel`,
and in `additional-config`: `finegrained_tp_config`, `enable_shared_expert_dp`,
`multistream_overlap_shared_expert`, `enable_flashcomm1`, `eplb_config`.

## 4. Quantization (accuracy-gated)

| Knob | Notes |
|---|---|
| `--quantization ascend` | W8A8 dynamic quantization *(unconfirmed on current main)*. |
| `--kv-cache-dtype int8` | INT8 KV cache *(unconfirmed on current main)*. |
| `additional-config` → `fp8_mode` | `mxfp8` or native FP8, for FP8 checkpoints. |
| `additional-config` → `quantized_all_reduce_config` | INT8 / MXFP8 all-reduce for large tensors. |

Quantization changes the numerics. The coordinator measures accuracy for
every quantization candidate and reverts any drop beyond the tolerance.

## 5. Speculative decoding (accuracy-gated)

`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` for models
with an MTP head. It trades per-step cost for fewer steps, so it helps at low
concurrency and can hurt at high concurrency. `additional-config` →
`rejection_sampler_config` controls entropy verification.

## 6. Scheduler (vLLM-Ascend specific, in `additional-config`)

`ascend_scheduler_config` → `short_request_first_config`, `batch_job_sched_config`,
`recompute_scheduler_enable`; `dyntra_lb_config`.

## 7. Communication (multi-NPU)

`mc2_comm_alg`, `enable_prefill_mc2`, `enable_fused_mc2`, `mega_moe_max_tokens`;
environment: `HCCL_BUFFSIZE`, `HCCL_RDMA_TC`, `HCCL_RDMA_SL`,
`HCCL_INTRA_ROCE_ENABLE`, `HCCL_OP_EXPANSION_MODE`.

## 8. Host-side

`additional-config` → `enable_cpu_binding`; environment `CPU_AFFINITY_CONF=1`,
`TASK_QUEUE_ENABLE`; `additional-config` → `ascend_warmup_config` (early kernel warmup).

## 9. Source and kernels

vLLM-Ascend ships Triton kernels under `vllm_ascend/ops/triton/` (sampling,
speculative decoding, fused add + RMSNorm, QKV RMSNorm + RoPE, SwiGLU) and
overrides upstream kernels through `vllm_ascend/triton_kernel_overrides.py`.
Custom aclnn operators live under `csrc/<op>/`. Hot operators in an LLM decode
profile are typically attention, matmul with all-reduce, RMSNorm and its
fusions, SwiGLU and MoE grouped matmul.
