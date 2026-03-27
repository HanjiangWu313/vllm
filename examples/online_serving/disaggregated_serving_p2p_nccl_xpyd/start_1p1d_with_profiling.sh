#!/bin/bash
# =============================================================================
# 1P1D P2P NCCL KV Cache Disaggregated Serving - WITH PROFILING
# =============================================================================
# Same as start_1p1d.sh but launches with torch profiler enabled.
# After servers are ready, it:
#   1. Starts profiling on both prefill & decode
#   2. Sends test requests through the proxy
#   3. Stops profiling
#   4. Verifies traces contain kv_transfer annotations
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
HF_CACHE="${HF_HOME:-/storage/home/hcoda1/0/hwu419/scratch/hugging_face_cache}"
PROXY_IP="${PROXY_IP:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-30001}"
PROXY_HTTP_PORT="${PROXY_HTTP_PORT:-18001}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-600}"

PREFILL_HTTP_PORT=20001
PREFILL_KV_PORT=21001
DECODE_HTTP_PORT=20002
DECODE_KV_PORT=22001

LOG_DIR="$SCRIPT_DIR"
TRACE_DIR="$SCRIPT_DIR/profiler_traces"
PREFILL_TRACE_DIR="$TRACE_DIR/prefill"
DECODE_TRACE_DIR="$TRACE_DIR/decode"

# Create trace output directories
mkdir -p "$PREFILL_TRACE_DIR" "$DECODE_TRACE_DIR"

echo "=== 1P1D P2P NCCL Setup (WITH PROFILING) ==="
echo "  Model:      $MODEL"
echo "  Node IP:    $PROXY_IP"
echo "  Proxy:      http://${PROXY_IP}:${PROXY_HTTP_PORT}"
echo "  Prefill:    GPU 0, http port $PREFILL_HTTP_PORT, kv port $PREFILL_KV_PORT"
echo "  Decode:     GPU 1, http port $DECODE_HTTP_PORT,  kv port $DECODE_KV_PORT"
echo "  Trace dir:  $TRACE_DIR"
echo ""

cleanup() {
    echo ""
    echo "Stopping all servers (proxy, prefill, decode)..."
    kill ${PROXY_PID:-}   2>/dev/null || true
    kill ${PREFILL_PID:-} 2>/dev/null || true
    kill ${DECODE_PID:-}  2>/dev/null || true
    wait ${PROXY_PID:-}   2>/dev/null || true
    wait ${PREFILL_PID:-} 2>/dev/null || true
    wait ${DECODE_PID:-}  2>/dev/null || true
    echo "Done."
    exit 0
}
trap cleanup INT TERM EXIT

# Helper: wait for a TCP port to accept connections (no /health required)
wait_for_tcp() {
    local port=$1
    local name=$2
    local start=$(date +%s)
    echo -n "Waiting for $name on port $port ..."
    while true; do
        if bash -c ">/dev/tcp/localhost/$port" 2>/dev/null; then
            echo " READY"
            return 0
        fi
        local now=$(date +%s)
        if (( now - start >= 30 )); then
            echo " TIMEOUT"
            return 1
        fi
        sleep 1
        echo -n "."
    done
}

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

# ----- Kill any stale processes on all used ports -----
echo "Clearing any stale processes..."
pkill -f "disagg_proxy_p2p_nccl_xpyd.py"      2>/dev/null && echo "  Stopped old proxy"   || true
pkill -f "vllm serve.*port $PREFILL_HTTP_PORT" 2>/dev/null && echo "  Stopped old prefill" || true
pkill -f "vllm serve.*port $DECODE_HTTP_PORT"  2>/dev/null && echo "  Stopped old decode"  || true
# Also free ports by PID if fuser is available
for PORT in $PROXY_HTTP_PORT $PROXY_PORT $PREFILL_HTTP_PORT $PREFILL_KV_PORT $DECODE_HTTP_PORT $DECODE_KV_PORT; do
    fuser -k ${PORT}/tcp 2>/dev/null || true
done
sleep 2

# ----- Launch Proxy -----
echo "Starting Proxy (HTTP :${PROXY_HTTP_PORT}, ZMQ discovery :${PROXY_PORT})..."
python "$SCRIPT_DIR/disagg_proxy_p2p_nccl_xpyd.py" \
    --host 0.0.0.0 \
    --http-port "$PROXY_HTTP_PORT" \
    --discovery-port "$PROXY_PORT" \
    > "$LOG_DIR/proxy.log" 2>&1 &
PROXY_PID=$!
echo "  Proxy PID: $PROXY_PID  (log: proxy.log)"
wait_for_tcp "$PROXY_HTTP_PORT" "Proxy"
echo ""

# ----- Launch Prefill (kv_producer) on GPU 0 WITH PROFILING -----
echo "Starting Prefill server (GPU 0) with profiling..."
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
    --profiler-config.profiler=torch \
    --profiler-config.torch_profiler_dir="$PREFILL_TRACE_DIR" \
    --profiler-config.torch_profiler_record_shapes=true \
    --profiler-config.execution_trace_observer=true \
    --profiler-config.ignore_frontend=true \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_producer\",\"kv_rank\":0,\"kv_parallel_size\":2,\"kv_buffer_size\":\"1e9\",\"kv_port\":\"$PREFILL_KV_PORT\",\"kv_connector_extra_config\":{\"proxy_ip\":\"$PROXY_IP\",\"proxy_port\":\"$PROXY_PORT\",\"http_ip\":\"$PROXY_IP\",\"http_port\":\"$PREFILL_HTTP_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"8\"}}" \
    > "$LOG_DIR/vllm_prefill_profiled.log" 2>&1 &
PREFILL_PID=$!
echo "  Prefill PID: $PREFILL_PID  (log: vllm_prefill_profiled.log)"

# ----- Launch Decode (kv_consumer) on GPU 1 WITH PROFILING -----
echo "Starting Decode server (GPU 1) with profiling..."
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
    --profiler-config.profiler=torch \
    --profiler-config.torch_profiler_dir="$DECODE_TRACE_DIR" \
    --profiler-config.torch_profiler_record_shapes=true \
    --profiler-config.execution_trace_observer=true \
    --profiler-config.ignore_frontend=true \
    --kv-transfer-config \
    "{\"kv_connector\":\"P2pNcclConnector\",\"kv_role\":\"kv_consumer\",\"kv_rank\":1,\"kv_parallel_size\":2,\"kv_buffer_size\":\"8e9\",\"kv_port\":\"$DECODE_KV_PORT\",\"kv_connector_extra_config\":{\"proxy_ip\":\"$PROXY_IP\",\"proxy_port\":\"$PROXY_PORT\",\"http_ip\":\"$PROXY_IP\",\"http_port\":\"$DECODE_HTTP_PORT\",\"send_type\":\"PUT_ASYNC\",\"nccl_num_channels\":\"8\"}}" \
    > "$LOG_DIR/vllm_decode_profiled.log" 2>&1 &
DECODE_PID=$!
echo "  Decode  PID: $DECODE_PID  (log: vllm_decode_profiled.log)"

echo ""
wait_for_server $PREFILL_HTTP_PORT "Prefill"
wait_for_server $DECODE_HTTP_PORT  "Decode"

echo ""
echo "=== Servers ready. Waiting for service-discovery registration ==="
# vLLM instances send ZMQ pings to the proxy every 3 s.
# Wait long enough for at least one ping from each instance to arrive.
sleep 8

echo ""
echo "=== Starting profiling workflow ==="
echo ""

# ----- Step 1: Start profiling on both instances -----
echo "[Step 1] Starting profiler on both instances..."
curl -s -X POST "http://localhost:${PREFILL_HTTP_PORT}/start_profile" && echo "  Prefill profiler: STARTED" || echo "  Prefill profiler: FAILED"
curl -s -X POST "http://localhost:${DECODE_HTTP_PORT}/start_profile"  && echo "  Decode  profiler: STARTED" || echo "  Decode  profiler: FAILED"
echo ""

# ----- Step 2: Send test requests through the proxy -----
# Use localhost since proxy, prefill, and decode all run on the same node.
# Sending to PROXY_IP (external interface) can fail due to firewall/routing.
NUM_REQUESTS="${NUM_REQUESTS:-3}"
echo "[Step 2] Sending $NUM_REQUESTS test requests through proxy at http://localhost:${PROXY_HTTP_PORT} ..."

# Disable exit-on-error for the entire request loop — curl/python failures are non-fatal
set +e
for i in $(seq 1 "$NUM_REQUESTS"); do
    echo -n "  Request $i/$NUM_REQUESTS ... "
    RESPONSE=$(curl -s --max-time 120 -X POST "http://localhost:${PROXY_HTTP_PORT}/v1/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"base_model\",\"prompt\":\"The capital of France is\",\"max_tokens\":20,\"temperature\":0}" \
        2>&1)
    CURL_RC=$?
    if [ $CURL_RC -ne 0 ]; then
        echo "FAILED (curl exit $CURL_RC — is the proxy running?)"
    else
        TEXT=$(echo "$RESPONSE" | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['choices'][0]['text'][:60])" 2>/dev/null)
        if [ -z "$TEXT" ]; then
            echo "FAILED (raw: ${RESPONSE:0:200})"
        else
            echo "done -> $TEXT"
        fi
    fi
    sleep 1
done
set -e
echo ""

# ----- Step 3: Stop profiling -----
echo "[Step 3] Stopping profiler on both instances (traces flushing to disk)..."
curl -s -X POST "http://localhost:${PREFILL_HTTP_PORT}/stop_profile" && echo "  Prefill profiler: STOPPED" || echo "  Prefill profiler: FAILED"
curl -s -X POST "http://localhost:${DECODE_HTTP_PORT}/stop_profile"  && echo "  Decode  profiler: STOPPED" || echo "  Decode  profiler: FAILED"

# Give a few seconds for trace files to be flushed
echo "  Waiting for trace files to flush..."
sleep 5
echo ""

# ----- Step 4: Verify trace files contain kv_transfer annotations -----
echo "[Step 4] Checking trace files for kv_transfer annotations..."
echo ""

check_trace() {
    local dir=$1
    local name=$2
    local files=$(find "$dir" -name "*.json*" -type f 2>/dev/null)
    
    if [ -z "$files" ]; then
        echo "  [$name] WARNING: No trace files found in $dir"
        return 1
    fi

    echo "  [$name] Trace files found:"
    for f in $files; do
        local size=$(du -h "$f" | cut -f1)
        echo "    $f ($size)"
    done

    # Search for kv_transfer annotations in the trace files
    # Trace files may be .json or .json.gz
    local found=0
    for f in $files; do
        local matches=""
        if [[ "$f" == *.gz ]]; then
            matches=$(zcat "$f" 2>/dev/null | grep -o '"kv_transfer\.[^"]*"' | sort -u | head -20)
        else
            matches=$(grep -o '"kv_transfer\.[^"]*"' "$f" 2>/dev/null | sort -u | head -20)
        fi
        if [ -n "$matches" ]; then
            found=1
            echo "  [$name] kv_transfer annotations found in $(basename $f):"
            echo "$matches" | sed 's/^/    /'
        fi
    done

    if [ $found -eq 0 ]; then
        echo "  [$name] WARNING: No kv_transfer annotations found in traces."
        echo "    This may be because no KV transfer occurred during the profiled window."
        echo "    Check that requests were routed through the proxy correctly."
        return 1
    fi
    return 0
}

check_trace "$PREFILL_TRACE_DIR" "Prefill" || true
echo ""
check_trace "$DECODE_TRACE_DIR" "Decode" || true
echo ""

# ----- Step 5: Report Execution Trace (Chakra ET) files -----
echo "[Step 5] Checking for Execution Trace (Chakra ET) files..."
for dir in "$PREFILL_TRACE_DIR" "$DECODE_TRACE_DIR"; do
    et_files=$(find "$dir" -name "*.et.json*" -type f 2>/dev/null)
    if [ -n "$et_files" ]; then
        for f in $et_files; do
            local_size=$(du -h "$f" | cut -f1)
            echo "  ET trace: $f ($local_size)"
        done
    else
        echo "  No .et.json files in $dir"
    fi
done
echo ""

echo "=== Profiling complete ==="
echo ""
echo "To view traces in TensorBoard:"
echo "  tensorboard --logdir=$TRACE_DIR"
echo ""
echo "To view traces in Chrome:"
echo "  Open chrome://tracing and load files from $TRACE_DIR"
echo ""
echo "Servers are still running. Press Ctrl-C to stop."
wait
