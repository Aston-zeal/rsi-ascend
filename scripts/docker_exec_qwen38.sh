#!/usr/bin/env bash
# Host-side adapter used by rsi-ascend server.command.
# The SSH user is a member of the docker group; no sudo password is needed.
set -eo pipefail

CONTAINER="${RSI_QWEN38_CONTAINER:-rsi-qwen38-a3}"
SCRIPT="${RSI_QWEN38_PD_SCRIPT:-/data/rsi-ascend/scripts/serve_qwen38_a3_pd_mm.sh}"
PID_FILE="/tmp/rsi-qwen38-pd-$(cat /proc/sys/kernel/random/uuid).pid"
DOCKER_ENV=(-e "RSI_PD_PID_FILE=$PID_FILE")
for name in ASCEND_CUSTOM_OPP_PATH PREFILL_EXTRA_ARGS DECODE_EXTRA_ARGS RSI_PD_PREFILL_LAYOUT RSI_PD_DECODE_MTP_TOKENS RSI_PD_LOG_DIR RSI_PD_TORCH_PROFILE_ROOT RSI_PD_SOURCE_SCOPE VLLM_MEDIA_CONNECTOR LOCAL_IP NIC_NAME; do
    value="${!name:-}"
    if [[ -n "$value" ]]; then
        DOCKER_ENV+=(-e "$name=$value")
    fi
done
source_checkout="${PYTHONPATH%%:*}"
python_path="${PYTHONPATH:-}"
if [[ -n "$source_checkout" && -e "$source_checkout/.git" && -d "$source_checkout/vllm_ascend" ]]; then
    DOCKER_ENV+=(-e "RSI_PD_SOURCE_CHECKOUT=$source_checkout")
    python_path="${python_path#"$source_checkout"}"
    python_path="${python_path#:}"
fi
if [[ -n "$python_path" ]]; then
    DOCKER_ENV+=(-e "PYTHONPATH=$python_path")
fi

terminate() {
    trap - TERM INT HUP
    docker exec "$CONTAINER" bash -c '
        marker=$1
        [[ -r "$marker" ]] || exit 0
        read -r pid < "$marker"
        [[ "$pid" =~ ^[0-9]+$ ]] || exit 1
        grep -Fzxq "RSI_PD_PID_FILE=$marker" "/proc/$pid/environ" 2>/dev/null || exit 0
        kill -TERM "$pid"
    ' rsi-stop "$PID_FILE" || true
    exit 143
}
trap terminate TERM INT HUP
docker exec "${DOCKER_ENV[@]}" "$CONTAINER" bash --noprofile --norc "$SCRIPT" "$@" &
wait "$!"
