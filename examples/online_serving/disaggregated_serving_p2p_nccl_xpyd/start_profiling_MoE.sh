#!/bin/bash
# =============================================================================
# MoE Expert-Parallel Profiling (2 GPUs, EP=2)
# =============================================================================
# Launches a single vLLM instance serving a Mixture-of-Experts model
# (Mixtral-8x7B-Instruct) with expert parallelism across 2 GPUs.
# The profiling workflow captures MoE routing / all2all communication
# in the torch profiler traces.
#
# Steps:
#   1. Start the vLLM server with --enable-expert-parallel and profiling
#   2. Wait for server readiness
#   3. Start profiling
#   4. Send test requests
#   5. Stop profiling
#   6. Verify traces contain MoE-related annotations
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the venv so vllm is on PATH
VENV_DIR="${VENV_DIR:-/home/hice1/hwu419/scratch/vllm/.venv}"
if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
fi

MODEL="${MODEL:-mistralai/Mixtral-8x7B-Instruct-v0.1}"
HF_CACHE="${HF_HOME:-/home/hice1/hwu419/scratch/hugging_face_cache}"
SERVER_HOST="${SERVER_HOST:-0.0.0.0}"
SERVER_PORT="${SERVER_PORT:-8000}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-1200}"

LOG_DIR="$SCRIPT_DIR"
TRACE_DIR="$SCRIPT_DIR/profiler_traces_moe"

# Create trace output directory
mkdir -p "$TRACE_DIR"

echo "=== MoE Expert-Parallel Profiling (2 GPUs, EP=2) ==="
echo "  Model:      $MODEL"
echo "  Server:     http://localhost:${SERVER_PORT}"
echo "  GPUs:       0,1 (expert parallel size 2)"
echo "  Trace dir:  $TRACE_DIR"
echo ""

cleanup() {
    echo ""
    echo "Stopping vLLM server..."
    kill ${SERVER_PID:-} 2>/dev/null || true
    wait ${SERVER_PID:-} 2>/dev/null || true
    echo "Done."
    exit 0
}
trap cleanup INT TERM EXIT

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

# ----- Kill any stale processes on the server port -----
echo "Clearing any stale processes..."
fuser -k ${SERVER_PORT}/tcp 2>/dev/null || true
sleep 2

# ----- Launch vLLM with Expert Parallelism and Profiling -----
echo "Starting vLLM server with EP=2 and profiling..."

# Profiling parameters (tune to control trace size & accuracy)
PROFILE_MAX_ITERS="${PROFILE_MAX_ITERS:-10}"   # fewer iterations → smaller traces → less OOM risk
MAX_SEQ="${MAX_SEQ:-16}"                        # limit concurrent seqs during profiling
MAX_BATCH_TOKENS="${MAX_BATCH_TOKENS:-2048}"    # limit batch tokens during profiling

HF_HOME="$HF_CACHE" \
CUDA_VISIBLE_DEVICES=0,1 \
vllm serve "$MODEL" \
    --host "$SERVER_HOST" \
    --port "$SERVER_PORT" \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name moe_model \
    --dtype float16 \
    --max-model-len 4096 \
    --max-num-batched-tokens "$MAX_BATCH_TOKENS" \
    --max-num-seqs "$MAX_SEQ" \
    --trust-remote-code \
    --gpu-memory-utilization 0.9 \
    --enforce-eager \
    --profiler-config.profiler=torch \
    --profiler-config.torch_profiler_dir="$TRACE_DIR" \
    --profiler-config.torch_profiler_record_shapes=true \
    --profiler-config.execution_trace_observer=true \
    --profiler-config.ignore_frontend=true \
    --profiler-config.enable_cuda_sync_events=true \
    --profiler-config.max_iterations="$PROFILE_MAX_ITERS" \
    > "$LOG_DIR/vllm_moe_ep2.log" 2>&1 &
SERVER_PID=$!
echo "  Server PID: $SERVER_PID  (log: vllm_moe_ep2.log)"

echo ""
wait_for_server "$SERVER_PORT" "vLLM (MoE EP=2)"

echo ""
echo "=== Server ready. Starting profiling workflow ==="
echo ""

# ----- Step 0: Warmup request (trigger lazy NCCL/EP init before profiling) -----
echo "[Step 0] Sending warmup request to trigger EP communicator initialization..."
WARMUP_RESPONSE=$(curl -s --max-time 600 -X POST "http://localhost:${SERVER_PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"moe_model\",\"prompt\":\"Warmup.\",\"max_tokens\":5,\"temperature\":0}" \
    2>&1)
WARMUP_RC=$?
if [ $WARMUP_RC -ne 0 ]; then
    echo "  Warmup FAILED (curl exit $WARMUP_RC) - continuing anyway"
else
    echo "  Warmup done (EP communicators and dispatch buffers initialized)"
fi
echo ""

# ----- Step 1: Start profiling -----
echo "[Step 1] Starting profiler..."
curl -s -X POST "http://localhost:${SERVER_PORT}/start_profile" && echo "  Profiler: STARTED" || echo "  Profiler: FAILED"
echo ""

# ----- Step 2: Send test requests -----
NUM_REQUESTS="${NUM_REQUESTS:-3}"
echo "[Step 2] Sending $NUM_REQUESTS test requests to http://localhost:${SERVER_PORT} ..."

set +e
for i in $(seq 1 "$NUM_REQUESTS"); do
    echo -n "  Request $i/$NUM_REQUESTS ... "
    RESPONSE=$(curl -s --max-time 120 -X POST "http://localhost:${SERVER_PORT}/v1/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"moe_model\",\"prompt\":\"Explain how mixture of experts models work in neural networks.\",\"max_tokens\":50,\"temperature\":0}" \
        2>&1)
    CURL_RC=$?
    if [ $CURL_RC -ne 0 ]; then
        echo "FAILED (curl exit $CURL_RC)"
    else
        TEXT=$(echo "$RESPONSE" | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['choices'][0]['text'][:80])" 2>/dev/null)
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
echo "[Step 3] Stopping profiler (traces flushing to disk)..."
curl -s -X POST "http://localhost:${SERVER_PORT}/stop_profile" && echo "  Profiler: STOPPED" || echo "  Profiler: FAILED"

echo "  Waiting for trace files to flush..."
sleep 5
echo ""

# ----- Step 4: Verify trace files contain MoE-related annotations -----
echo "[Step 4] Checking trace files for MoE / expert-parallel annotations..."
echo ""

check_trace() {
    local dir=$1
    local files=$(find "$dir" -name "*.json*" -type f 2>/dev/null)

    if [ -z "$files" ]; then
        echo "  WARNING: No trace files found in $dir"
        return 1
    fi

    echo "  Trace files found:"
    for f in $files; do
        local size=$(du -h "$f" | cut -f1)
        echo "    $f ($size)"
    done

    # Search for MoE-related annotations:
    #   - fused_moe / FusedMoE (MoE kernel)
    #   - all2all / alltoall / allgather / reduce_scatter (EP communication)
    #   - expert / routing / topk (routing stage)
    local found=0
    local patterns=("fused_moe" "FusedMoE" "all2all" "alltoall" "allgather" "reduce_scatter" "expert" "moe" "topk")

    for f in $files; do
        local matches=""
        for pat in "${patterns[@]}"; do
            local m=""
            if [[ "$f" == *.gz ]]; then
                m=$(zcat "$f" 2>/dev/null | grep -oi "\"[^\"]*${pat}[^\"]*\"" | sort -u | head -10)
            else
                m=$(grep -oi "\"[^\"]*${pat}[^\"]*\"" "$f" 2>/dev/null | sort -u | head -10)
            fi
            if [ -n "$m" ]; then
                matches="${matches}${m}\n"
            fi
        done
        if [ -n "$matches" ]; then
            found=1
            echo "  MoE-related annotations found in $(basename $f):"
            echo -e "$matches" | sort -u | head -30 | sed 's/^/    /'
        fi
    done

    if [ $found -eq 0 ]; then
        echo "  WARNING: No MoE-related annotations found in traces."
        echo "    Traces may still contain relevant data — inspect in chrome://tracing."
        return 1
    fi
    return 0
}

check_trace "$TRACE_DIR" || true
echo ""

# ----- Step 5: Report Execution Trace (Chakra ET) files -----
echo "[Step 5] Checking for Execution Trace (Chakra ET) files..."
et_files=$(find "$TRACE_DIR" -name "*.et.json*" -type f 2>/dev/null)
if [ -n "$et_files" ]; then
    for f in $et_files; do
        local_size=$(du -h "$f" | cut -f1)
        echo "  ET trace: $f ($local_size)"
    done
else
    echo "  No .et.json files in $TRACE_DIR"
fi
echo ""

# ----- Step 6: Check for CUDA sync events in traces -----
echo "[Step 6] Checking traces for CUDA synchronization events..."
pt_files=$(find "$TRACE_DIR" -name "*.pt.trace.json*" -type f 2>/dev/null)
has_sync=0
for f in $pt_files; do
    if [[ "$f" == *.gz ]]; then
        sync_count=$(zcat "$f" 2>/dev/null | grep -ci "cuda_sync" || true)
    else
        sync_count=$(grep -ci "cuda_sync" "$f" 2>/dev/null || true)
    fi
    if [ "$sync_count" -gt 0 ]; then
        has_sync=1
        echo "  $f: $sync_count cuda_sync events (good)"
    else
        echo "  $f: NO cuda_sync events"
    fi
done
echo ""
if [ "$has_sync" -eq 0 ]; then
    echo "  WARNING: No CUDA sync events found in any trace."
    echo "    chakra_trace_link's critical path analysis will be skipped (no sync deps)."
    echo "    To enable, add enable_cuda_sync_events=True to the torch profiler's"
    echo "    ExperimentalConfig (requires patching vLLM's TorchProfilerWrapper)."
    echo ""
fi

# # ----- Step 7: Run chakra_trace_link if both ET + PT traces exist -----
# echo "[Step 7] Attempting chakra_trace_link for each rank..."
# et_files=$(find "$TRACE_DIR" -name "*.et.json*" -type f 2>/dev/null)
# for et_file in $et_files; do
#     # Extract rank from filename: *-rank-N.et.json*
#     rank=$(echo "$et_file" | grep -oP '(?<=-rank-)\d+')
#     if [ -z "$rank" ]; then
#         echo "  Could not determine rank from $et_file — skipping"
#         continue
#     fi

#     # Find matching PT trace for this rank
#     pt_file=$(find "$TRACE_DIR" -name "*-rank-${rank}*.pt.trace.json*" -type f 2>/dev/null | head -1)
#     if [ -z "$pt_file" ]; then
#         echo "  No PT trace found for rank $rank — skipping"
#         continue
#     fi

#     output_file="$TRACE_DIR/rank${rank}_moe_linked.json"
#     echo "  Linking rank $rank:"
#     echo "    ET:  $et_file"
#     echo "    PT:  $pt_file"
#     echo "    Out: $output_file"

#     set +e
#     chakra_trace_link \
#         --chakra-host-trace "$et_file" \
#         --chakra-device-trace "$pt_file" \
#         --output-file "$output_file" \
#         --rank "$rank" \
#         2>&1 | tail -20
#     LINK_RC=$?
#     set -e

#     if [ $LINK_RC -eq 0 ] && [ -f "$output_file" ]; then
#         local_size=$(du -h "$output_file" | cut -f1)
#         echo "    SUCCESS ($local_size)"
#     else
#         echo "    FAILED (exit code $LINK_RC)"
#         echo "    If OOM, try reducing PROFILE_MAX_ITERS or MAX_SEQ."
#     fi
#     echo ""
# done

echo "=== Profiling complete ==="
echo ""
echo "Trace files in: $TRACE_DIR"
echo ""
echo "To view traces in TensorBoard:"
echo "  tensorboard --logdir=$TRACE_DIR"
echo ""
echo "To view traces in Chrome:"
echo "  Open chrome://tracing and load files from $TRACE_DIR"
echo ""
echo "To manually run chakra_trace_link:"
echo "  chakra_trace_link \\"
echo "    --chakra-host-trace <ET_FILE>.et.json \\"
echo "    --chakra-device-trace <PT_FILE>.pt.trace.json.gz \\"
echo "    --output-file ./rank0_moe.json --rank 0"
echo ""
echo "Tuning tips if chakra_trace_link OOMs:"
echo "  - Reduce PROFILE_MAX_ITERS (currently $PROFILE_MAX_ITERS)"
echo "  - Reduce MAX_SEQ (currently $MAX_SEQ) and MAX_BATCH_TOKENS (currently $MAX_BATCH_TOKENS)"
echo "  - Fewer NUM_REQUESTS (currently $NUM_REQUESTS)"
echo ""
echo "Server is still running. Press Ctrl-C to stop."
wait
