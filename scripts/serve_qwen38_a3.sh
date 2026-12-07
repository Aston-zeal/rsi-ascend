#!/usr/bin/env bash
# Qwen3.8-Flash-Next W4A8, official vLLM-Ascend A3 single-node recipe.
# Run inside the rsi-qwen38-a3 container. Model files are mounted from the host.
set -eo pipefail

MODEL_PATH="${MODEL_PATH:-/data/rsi-ascend/models/Qwen3.8-Flash-Next-w4a8}"
PORT="${PORT:-8088}"

# rsi-ascend may prepend a model path and append per-candidate vLLM flags.
# Later argparse values override the stock recipe, allowing measured tuning.
if [[ $# -gt 0 && "$1" != --* ]]; then
    MODEL_PATH="$1"
    shift
fi

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export HCCL_OP_EXPANSION_MODE=AIV

exec vllm serve "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --served-model-name qwen3.8-flash-next \
    --trust-remote-code \
    --quantization ascend \
    --tensor-parallel-size 8 \
    --data-parallel-size 1 \
    --enable-expert-parallel \
    --max-model-len 131072 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.93 \
    --enable-prefix-caching \
    --mamba-cache-mode align \
    --async-scheduling \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
    --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
    "$@"
