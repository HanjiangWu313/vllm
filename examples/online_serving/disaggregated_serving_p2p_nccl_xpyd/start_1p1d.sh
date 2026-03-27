#!/bin/bash
# =============================================================================
# 1P1D P2P NCCL KV Cache Disaggregated Serving - Single Node, 2 GPUs
# =============================================================================
# Proxy (already running):  HTTP port 18001,  ZMQ discovery port 30001
# Prefill:  GPU 0,  HTTP port 20001,  KV port 21001
# Decode:   GPU 1,  HTTP port 20002,  KV port 22001
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
HF_CACHE="${HF_HOME:-/storage/home/hcoda1/0/hwu419/scratch/hugging_face_cache}"
PROXY_IP="172.27.159.253"
PROXY_PORT="30001"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-600}"

PREFILL_HTTP_PORT=20001
PREFILL_KV_PORT=21001
DECODE_HTTP_PORT=20002
DECODE_KV_PORT=22001

LOG_DIR="$SCRIPT_DIR"

echo "=== 1P1D P2P NCCL Setup ==="
echo "  Model:   $MODEL"
echo "  Node IP: $PROXY_IP"
echo "  Proxy:   http://${PROXY_IP}:18001  (ZMQ discovery: ${PROXY_IP}:${PROXY_PORT})"
echo "  Prefill: GPU 0, http port $PREFILL_HTTP_PORT, kv port $PREFILL_KV_PORT"
echo "  Decode:  GPU 1, http port $DECODE_HTTP_PORT,  kv port $DECODE_KV_PORT"
echo ""

cleanup() {
    echo "Stopping prefill and decode servers..."
    pkill -f "vllm serve.*port $PREFILL_HTTP_PORT" 2>/dev/null || true
    pkill -f "vllm serve.*port $DECODE_HTTP_PORT"  2>/dev/null || true
    exit 0
}
trap cleanup INT TERM

wait_for_server() {
    local port=$1
    local name=$2
    local start=$(date +%s)
    echo -n "Waiting for $name on port $port ..."
    while true; do
        if curl -sf "http://localhost:${port}/health" >/dev/null 2>&1; then
            echo " READY"
            return 0
        fi
        local now=$(date +%s)
        if (( now - start >= TIMEOUT_SECONDS )); then
            echo " TIMEOUT"
            return 1
        fi
        sleep 3
        echo -n "."
    done
}

# Kill any stale instances on these ports
pkill -f "vllm serve.*port $PREFILL_HTTP_PORT" 2>/dev/null && echo "Stopped old prefill" || true
pkill -f "vllm serve.*port $DECODE_HTTP_PORT"  2>/dev/null && echo "Stopped old decode"  || true
sleep 2

# ----- Launch Prefill (kv_producer) on GPU 0 -----
echo "Starting Prefill server (GPU 0) ..."
HF_HOME="$HF_CACHE" \
CUDA_VISIBLE_DEVICES=0 \
vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port $PREFILL_HTTP_PORT \
    --tensor-parallel-size 1 \
    --seed 1024 \
    --served-model-name base_model \
    --dtype float16 \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --gpu-memory-utilization 0.9 \
    --enforce-eager \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_producer\",\"kv_buffer_size\":\"1e1\",\"kv_port\":\"$PREFILL_KV_PORT\",\"kv_connector_extra_config\":{\"proxy_ip\":\"$PROXY_IP\",\"proxy_port\":\"$PROXY_PORT\",\"http_port\":\"$PREFILL_HTTP_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"8\"}}" \
    > "$LOG_DIR/vllm_prefill.log" 2>&1 &
PREFILL_PID=$!
echo "  Prefill PID: $PREFILL_PID  (log: vllm_prefill.log)"

# ----- Launch Decode (kv_consumer) on GPU 1 -----
echo "Starting Decode server (GPU 1) ..."
HF_HOME="$HF_CACHE" \
CUDA_VISIBLE_DEVICES=1 \
vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port $DECODE_HTTP_PORT \
    --tensor-parallel-size 1 \
    --seed 1024 \
    --served-model-name base_model \
    --dtype float16 \
    --max-model-len 10000 \
    --max-num-batched-tokens 10000 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --gpu-memory-utilization 0.7 \
    --enforce-eager \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_consumer\",\"kv_buffer_size\":\"8e9\",\"kv_port\":\"$DECODE_KV_PORT\",\"kv_connector_extra_config\":{\"proxy_ip\":\"$PROXY_IP\",\"proxy_port\":\"$PROXY_PORT\",\"http_port\":\"$DECODE_HTTP_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"8\"}}" \
    > "$LOG_DIR/vllm_decode.log" 2>&1 &
DECODE_PID=$!
echo "  Decode  PID: $DECODE_PID  (log: vllm_decode.log)"

echo ""
wait_for_server $PREFILL_HTTP_PORT "Prefill"
wait_for_server $DECODE_HTTP_PORT  "Decode"

echo ""
echo "=== All servers ready!  Test with: ==="
echo ""
echo "  curl -X POST http://${PROXY_IP}:18001/v1/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\":\"base_model\",\"prompt\":\"San Francisco is a\",\"max_tokens\":10,\"temperature\":0}'"
echo ""
echo "Press Ctrl-C to stop all servers."
wait
