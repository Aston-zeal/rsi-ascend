#!/usr/bin/env bash
# Qwen3.8-Flash-Next W4A8 multimodal A3 PD service.
# Official 10k image/text topology: P TP4xPP2 on 0-7; D TP2xDP4 on 8-15.
# PLE host offload is omitted because this checkpoint's PLE tables are INT8.
set -eo pipefail

MODEL_PATH="${MODEL_PATH:-/data/rsi-ascend/models/Qwen3.8-Flash-Next-w4a8}"
: "${LOCAL_IP:?set LOCAL_IP to the PD network address in your local target}"
: "${NIC_NAME:?set NIC_NAME to its network interface in your local target}"
PD_LOG_DIR="${RSI_PD_LOG_DIR:-/data/rsi-ascend/logs/pd}"
DECODE_MTP_TOKENS="${RSI_PD_DECODE_MTP_TOKENS:-3}"
[[ "$DECODE_MTP_TOKENS" =~ ^[1-5]$ ]] || { echo "RSI_PD_DECODE_MTP_TOKENS must be between 1 and 5" >&2; exit 2; }
case "${RSI_PD_PREFILL_LAYOUT:-tp4pp2}" in
    tp4pp2)
        PREFILL_TP=4 PREFILL_PP=2 PREFILL_PARTITION=24,24
        PREFILL_KV='{"dp_size":1,"tp_size":4,"pp_size":2,"pp_layer_partition":"24,24"}'
        ;;
    tp8pp1)
        PREFILL_TP=8 PREFILL_PP=1 PREFILL_PARTITION=
        PREFILL_KV='{"dp_size":1,"tp_size":8,"pp_size":1}'
        ;;
    *) echo "unsupported Prefill layout: $RSI_PD_PREFILL_LAYOUT" >&2; exit 2 ;;
esac
CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
SOURCE_CHECKOUT="${RSI_PD_SOURCE_CHECKOUT:-}"
mkdir -p "$PD_LOG_DIR"

if [[ $# -gt 0 && "$1" != --* ]]; then
    MODEL_PATH="$1"
    shift
fi

# rsi-ascend appends generic server flags. PD owns its multiple host/port flags.
# Common performance flags are forwarded to both roles; unknown flags are denied
# so a candidate can never report a change that was silently ignored.
COMMON_EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host|--port|--served-model-name|--profiler-config|--tensor-parallel-size|--pipeline-parallel-size|--data-parallel-size)
            [[ $# -ge 2 ]] || { echo "missing value for $1" >&2; exit 2; }
            shift 2
            ;;
        --additional-config)
            [[ $# -ge 2 ]] || { echo "missing value for $1" >&2; exit 2; }
            if [[ "$2" != "{}" ]]; then
                echo "PD additional-config overrides require explicit role-specific support" >&2
                exit 2
            fi
            shift 2
            ;;
        --max-num-seqs|--max-num-batched-tokens|--gpu-memory-utilization|--max-model-len)
            [[ $# -ge 2 ]] || { echo "missing value for $1" >&2; exit 2; }
            COMMON_EXTRA+=("$1" "$2")
            shift 2
            ;;
        --enable-prefix-caching|--no-enable-prefix-caching|--enable-chunked-prefill|--no-enable-chunked-prefill)
            COMMON_EXTRA+=("$1")
            shift
            ;;
        *)
            echo "unsupported PD tuning argument: $1" >&2
            exit 2
            ;;
    esac
done

validate_role_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --max-num-seqs|--max-num-batched-tokens|--max-model-len|--gpu-memory-utilization)
                [[ $# -ge 2 && "$2" != --* ]] || { echo "missing role-specific value for $1" >&2; return 2; }
                shift 2
                ;;
            --enable-prefix-caching|--no-enable-prefix-caching|--enable-chunked-prefill|--no-enable-chunked-prefill)
                shift
                ;;
            *)
                echo "unsupported role-specific PD tuning argument: $1" >&2
                return 2
                ;;
        esac
    done
}
read -r -a PREFILL_ROLE_EXTRA <<< "${PREFILL_EXTRA_ARGS:-}"
read -r -a DECODE_ROLE_EXTRA <<< "${DECODE_EXTRA_ARGS:-}"
validate_role_args "${PREFILL_ROLE_EXTRA[@]}"
validate_role_args "${DECODE_ROLE_EXTRA[@]}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

ROUTER_RELATIVE_PATH=examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
ROUTER_SCRIPT="/vllm-workspace/vllm-ascend/$ROUTER_RELATIVE_PATH"
PREFILL_SOURCE_ENV=()
DECODE_SOURCE_ENV=()
PREFILL_COMMAND=(vllm serve)
if [[ -n "$SOURCE_CHECKOUT" ]]; then
    if [[ ! -r "$SOURCE_CHECKOUT/vllm_ascend/__init__.py" ]]; then
        echo "candidate source checkout is unavailable in the service container: $SOURCE_CHECKOUT" >&2
        exit 2
    fi
    candidate_pythonpath="$SOURCE_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
    case "${RSI_PD_SOURCE_SCOPE:-all}" in
        all)
            ROUTER_SCRIPT="$SOURCE_CHECKOUT/$ROUTER_RELATIVE_PATH"
            if [[ ! -r "$ROUTER_SCRIPT" ]]; then
                echo "candidate route server is unavailable in $SOURCE_CHECKOUT" >&2
                exit 2
            fi
            export PYTHONPATH="$candidate_pythonpath" PYTHONDONTWRITEBYTECODE=1
            ;;
        prefill) PREFILL_SOURCE_ENV=("PYTHONPATH=$candidate_pythonpath" "PYTHONDONTWRITEBYTECODE=1") ;;
        decode) DECODE_SOURCE_ENV=("PYTHONPATH=$candidate_pythonpath" "PYTHONDONTWRITEBYTECODE=1") ;;
        qsa-prefill)
            qsa_overlay="$SOURCE_CHECKOUT/rsi_qsa_overlay"
            if [[ ! -r "$qsa_overlay/sitecustomize.py" ]]; then
                echo "candidate QSA import hook is unavailable in $SOURCE_CHECKOUT" >&2
                exit 2
            fi
            PREFILL_SOURCE_ENV=("PYTHONPATH=$qsa_overlay${PYTHONPATH:+:$PYTHONPATH}" "PYTHONDONTWRITEBYTECODE=1")
            ;;
        media-prefill)
            connector="$SOURCE_CHECKOUT/vllm_ascend/media_connector.py"
            if [[ ! -r "$connector" ]]; then
                echo "candidate media connector is unavailable in $SOURCE_CHECKOUT" >&2
                exit 2
            fi
            PREFILL_COMMAND=(python -B -P "$connector" serve)
            ;;
        *) echo "unsupported RSI_PD_SOURCE_SCOPE: $RSI_PD_SOURCE_SCOPE" >&2; exit 2 ;;
    esac
    if [[ "${VLLM_MEDIA_CONNECTOR:-}" == "ascend-http" ]]; then
        case "${RSI_PD_SOURCE_SCOPE:-all}" in
            qsa-prefill)
                connector="$SOURCE_CHECKOUT/vllm_ascend/media_connector.py"
                if [[ ! -r "$connector" ]]; then
                    echo "candidate media connector is unavailable in $SOURCE_CHECKOUT" >&2
                    exit 2
                fi
                PREFILL_COMMAND=(python -B -P "$connector" serve)
                ;;&
            prefill|media-prefill|qsa-prefill)
                PREFILL_SOURCE_ENV+=("VLLM_MEDIA_CONNECTOR=$VLLM_MEDIA_CONNECTOR")
                unset VLLM_MEDIA_CONNECTOR
                ;;
            decode) DECODE_SOURCE_ENV+=("VLLM_MEDIA_CONNECTOR=$VLLM_MEDIA_CONNECTOR"); unset VLLM_MEDIA_CONNECTOR ;;
        esac
    fi
fi
if [[ -n "$CUSTOM_OPP_PATH" && "${ASCEND_CUSTOM_OPP_PATH:-}" != "$CUSTOM_OPP_PATH" ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$CUSTOM_OPP_PATH${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY all_proxy ALL_PROXY
export VLLM_HOST_IP="$LOCAL_IP"
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export no_proxy="localhost,127.0.0.1,$LOCAL_IP"
export NO_PROXY="$no_proxy"
export VLLM_USE_MODELSCOPE=True
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export VLLM_ASCEND_PLE_BACKEND=torch
export PYTHONHASHSEED=0
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

torch_profile_config() {
    python -c 'import json,sys; print(json.dumps({"profiler":"torch","torch_profiler_dir":sys.argv[1],"ignore_frontend":True,"max_iterations":8,"torch_profiler_with_stack":False,"torch_profiler_record_shapes":True}))' "$1"
}
PREFILL_PROFILE_ARGS=()
if [[ -n "${RSI_PD_TORCH_PROFILE_ROOT:-}" ]]; then
    mkdir -p "$RSI_PD_TORCH_PROFILE_ROOT/prefill" "$RSI_PD_TORCH_PROFILE_ROOT/decode-0"
    PREFILL_PROFILE_ARGS=(--profiler-config "$(torch_profile_config "$RSI_PD_TORCH_PROFILE_ROOT/prefill")")
fi

exec 9>"$PD_LOG_DIR/.launcher.lock"
flock -n 9 || { echo "Another PD launcher holds $PD_LOG_DIR/.launcher.lock" >&2; exit 1; }
python - <<'PY'
import socket

for port in (25568, 25569, 25570, 25579, 25589, 25599):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("0.0.0.0", port))
        except OSError as exc:
            raise SystemExit(f"PD port {port} is already in use: {exc}") from exc
PY

PIDS=()
cleanup() {
    trap - EXIT
    trap '' INT TERM HUP
    for pid in "${PIDS[@]:-}"; do
        [[ -n "$pid" ]] && kill -TERM -- "-$pid" 2>/dev/null || true
    done
    sleep 5
    for pid in "${PIDS[@]:-}"; do
        [[ -n "$pid" ]] && kill -KILL -- "-$pid" 2>/dev/null || true
    done
    if [[ -n "${RSI_PD_PID_FILE:-}" ]]; then
        rm -f -- "$RSI_PD_PID_FILE"
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
if [[ -n "${RSI_PD_PID_FILE:-}" ]]; then
    printf '%s\n' "$$" > "$RSI_PD_PID_FILE"
fi

# Prefill: TP4 x PP2, vision encoder data mode, no prefix cache in the stock recipe.
unset HCCL_INTRA_ROCE_ENABLE ASCEND_GLOBAL_RESOURCE_CONFIG ASCEND_LOCAL_COMM_RES
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_NPU_SOCKET_PORT_RANGE=61400-61499
export HCCL_BUFFSIZE=4096
unset VLLM_PP_LAYER_PARTITION
if [[ -n "$PREFILL_PARTITION" ]]; then
    export VLLM_PP_LAYER_PARTITION="$PREFILL_PARTITION"
fi
setsid env "${PREFILL_SOURCE_ENV[@]}" "${PREFILL_COMMAND[@]}" "$MODEL_PATH" \
    --host 0.0.0.0 --port 25568 --served-model-name qwen38-flash-next-a3-pd \
    --trust-remote-code --mm-encoder-tp-mode data --quantization ascend \
    --tensor-parallel-size "$PREFILL_TP" --pipeline-parallel-size "$PREFILL_PP" --data-parallel-size 1 --data-parallel-size-local 1 \
    --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching --async-scheduling --enable-expert-parallel \
    --compilation-config '{"cudagraph_mode":"NONE"}' \
    --additional-config '{"enable_shared_expert_dp":false,"enable_flashcomm1":true,"enable_prefill_mc2":true,"enable_fused_mc2":0,"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}' \
    --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
    --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_producer\",\"kv_port\":34600,\"kv_connector_extra_config\":{\"prefill\":$PREFILL_KV,\"decode\":{\"dp_size\":4,\"tp_size\":2}}}" \
    "${COMMON_EXTRA[@]}" "${PREFILL_ROLE_EXTRA[@]}" "${PREFILL_PROFILE_ARGS[@]}" \
    > "$PD_LOG_DIR/prefill.log" 2>&1 9>&- &
PIDS+=("$!")
PREFILL_PID=$!

# Decode: four explicit DP ranks, each TP2 and its own API/KV port.
unset VLLM_PP_LAYER_PARTITION
export HCCL_NPU_SOCKET_PORT_RANGE=61500-61599
export HCCL_BUFFSIZE=512
export HCCL_OP_EXPANSION_MODE=AIV
for rank in 0 1 2 3; do
    first_device=$((8 + rank * 2))
    api_port=$((25569 + rank * 10))
    kv_port=$((32700 + rank * 20))
    DECODE_PROFILE_ARGS=()
    if [[ "$rank" -eq 0 && -n "${RSI_PD_TORCH_PROFILE_ROOT:-}" ]]; then
        DECODE_PROFILE_ARGS=(--profiler-config "$(torch_profile_config "$RSI_PD_TORCH_PROFILE_ROOT/decode-0")")
    fi
    ASCEND_RT_VISIBLE_DEVICES="${first_device},$((first_device + 1))" \
    setsid env "${DECODE_SOURCE_ENV[@]}" vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 --port "$api_port" --served-model-name qwen38-flash-next-a3-pd \
        --trust-remote-code --quantization ascend --tensor-parallel-size 2 \
        --data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank "$rank" \
        --data-parallel-address "$LOCAL_IP" --data-parallel-rpc-port 29569 \
        --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 \
        --no-enable-prefix-caching --async-scheduling --enable-expert-parallel \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
        --speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":$DECODE_MTP_TOKENS}" \
        --kv-transfer-config "{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"kv_consumer\",\"kv_port\":\"$kv_port\",\"kv_connector_extra_config\":{\"prefill\":$PREFILL_KV,\"decode\":{\"dp_size\":4,\"tp_size\":2}}}" \
        "${COMMON_EXTRA[@]}" "${DECODE_ROLE_EXTRA[@]}" "${DECODE_PROFILE_ARGS[@]}" \
        > "$PD_LOG_DIR/decode-${rank}.log" 2>&1 9>&- &
    PIDS+=("$!")
done

# Wait for all five model endpoints before starting the router.
for i in $(seq 1 480); do
    ready=1
    for port in 25568 25569 25579 25589 25599; do
        curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 || ready=0
    done
    [[ $ready -eq 1 ]] && break
    for pid in "${PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            status=0
            wait "$pid" || status=$?
            echo "PD engine process $pid exited before readiness with status $status" >&2
            exit 1
        fi
    done
    [[ $i -eq 480 ]] && { echo "PD engine readiness timeout" >&2; exit 1; }
    sleep 10
done

setsid python "$ROUTER_SCRIPT" \
    --host 0.0.0.0 --port 25570 \
    --prefiller-hosts "$LOCAL_IP" --prefiller-ports 25568 \
    --decoder-hosts "$LOCAL_IP" "$LOCAL_IP" "$LOCAL_IP" "$LOCAL_IP" \
    --decoder-ports 25569 25579 25589 25599 \
    > "$PD_LOG_DIR/routeserver.log" 2>&1 9>&- &
PIDS+=("$!")
ROUTER_PID=$!

for i in $(seq 1 60); do
    curl -fsS --max-time 5 http://127.0.0.1:25570/healthcheck >/dev/null 2>&1 && break
    kill -0 "$ROUTER_PID" 2>/dev/null || { echo "routeserver exited" >&2; exit 1; }
    [[ $i -eq 60 ]] && { echo "routeserver readiness timeout" >&2; exit 1; }
    sleep 2
done

echo "PD service ready: proxy=25570 prefill=25568 decode=25569,25579,25589,25599"
date -Is > "$PD_LOG_DIR/ready.time"
wait -n
echo "A PD component exited; stopping the complete service" >&2
exit 1
