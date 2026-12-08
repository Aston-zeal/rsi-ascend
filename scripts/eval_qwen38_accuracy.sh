#!/usr/bin/env bash
set -eo pipefail
BENCHMARK="${1:?gpqa or mme is required}"
exec docker exec \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e RSI_ACCURACY_OUT_DIR="${RSI_ACCURACY_OUT_DIR:?accuracy output directory is required}" \
  -e RSI_STACK_FINGERPRINT="${RSI_STACK_FINGERPRINT:-}" \
  "${RSI_QWEN38_EVAL_CONTAINER:-rsi-qwen38-eval}" python /data/rsi-ascend/scripts/run_aisbench_accuracy.py --benchmark "$BENCHMARK"
