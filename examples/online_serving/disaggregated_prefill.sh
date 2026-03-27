#!/bin/bash
# This file demonstrates the example usage of disaggregated prefilling
# We will launch 2 vllm instances (1 for prefill and 1 for decode),
# and then transfer the KV cache between them.

set -xe

# Load environment variables and activate venv
source ~/.bashrc
source /storage/home/hcoda1/0/hwu419/scratch/hanjiang/inference/vllm/.venv/bin/activate

echo "🚧🚧 Warning: The usage of disaggregated prefill is experimental and subject to change 🚧🚧"
sleep 1

# Kill any leftover processes from previous runs that may hold ports
# Configurable ports (change these if defaults conflict on shared nodes)
PROXY_HTTP_PORT=${PROXY_HTTP_PORT:-18001}
PROXY_DISCOVERY_PORT=${PROXY_DISCOVERY_PORT:-38001}

echo "Cleaning up stale processes on ports 8100, 8200, ${PROXY_HTTP_PORT}, 14579, 14580, ${PROXY_DISCOVERY_PORT}..."
for port in 8100 8200 "${PROXY_HTTP_PORT}" 14579 14580 "${PROXY_DISCOVERY_PORT}"; do
    fuser -k "${port}/tcp" 2>/dev/null || true
done
pkill -f "disagg_proxy_p2p_nccl_xpyd" 2>/dev/null || true
pkill -f "disagg_prefill_proxy_server" 2>/dev/null || true
sleep 2

# meta-llama/Meta-Llama-3.1-8B-Instruct or deepseek-ai/DeepSeek-V2-Lite
MODEL_NAME=${HF_MODEL_NAME:-meta-llama/Meta-Llama-3.1-8B-Instruct}

# Cleanup function – kill entire process group so subshells die too
cleanup() {
    echo "Caught signal, cleaning up..."
    trap - INT TERM  # prevent re-entry
    kill -9 0 2>/dev/null  # kill whole process group
    wait 2>/dev/null
    echo "Cleanup complete. Exiting."
    exit 1
}
trap 'cleanup' INT TERM


if [[ -z "${VLLM_HOST_IP:-}" ]]; then
    export VLLM_HOST_IP=127.0.0.1
    echo "Using default VLLM_HOST_IP=127.0.0.1 (override by exporting VLLM_HOST_IP before running this script)"
else
    echo "Using provided VLLM_HOST_IP=${VLLM_HOST_IP}"
fi


# install dependencies required for disagg prefill proxy
for pkg in quart msgpack pyzmq; do
    python3 -c "import ${pkg/pyzmq/zmq}" &> /dev/null || python3 -m pip install "$pkg"
done

# a function that waits vLLM server to start (max 10 min, Ctrl+C safe)
wait_for_server() {
  local port=$1
  local elapsed=0
  echo "Waiting for server on port ${port}..."
  while ! curl -sf -o /dev/null "http://localhost:${port}/v1/models" 2>/dev/null; do
      sleep 2
      elapsed=$((elapsed + 2))
      if [[ $elapsed -ge 600 ]]; then
          echo "ERROR: Server on port ${port} did not start within 600s"
          return 1
      fi
  done
  echo "Server on port ${port} is ready (${elapsed}s)"
  return 0
}


# Determine script directory for reliable relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Launch the xpyd proxy FIRST so its ZMQ service-discovery listener
# (port 30001) is ready when the vLLM instances start sending pings.
python3 "${SCRIPT_DIR}/disaggregated_serving_p2p_nccl_xpyd/disagg_proxy_p2p_nccl_xpyd.py" \
    --http-port "${PROXY_HTTP_PORT}" --discovery-port "${PROXY_DISCOVERY_PORT}" &
PROXY_PID=$!
sleep 3

# Verify the proxy started successfully
if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    echo "ERROR: xpyd proxy failed to start (PID $PROXY_PID). Check ports ${PROXY_HTTP_PORT}/${PROXY_DISCOVERY_PORT}."
    exit 1
fi
echo "xpyd proxy running (PID $PROXY_PID) on HTTP:${PROXY_HTTP_PORT} ZMQ:${PROXY_DISCOVERY_PORT}"

# You can also adjust --kv-ip and --kv-port for distributed inference.

# prefilling instance, which is the KV producer
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL_NAME \
    --host 0.0.0.0 \
    --port 8100 \
    --max-model-len 100 \
    --gpu-memory-utilization 0.8 \
    --trust-remote-code \
    --kv-transfer-config \
    '{"kv_connector":"P2pNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":"1e9","kv_port":"14579","kv_connector_extra_config":{"proxy_ip":"'"$VLLM_HOST_IP"'","proxy_port":"'"$PROXY_DISCOVERY_PORT"'","http_ip":"'"$VLLM_HOST_IP"'","http_port":"8100","send_type":"PUT"}}' &

# decoding instance, which is the KV consumer  
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL_NAME \
    --host 0.0.0.0 \
    --port 8200 \
    --max-model-len 100 \
    --gpu-memory-utilization 0.8 \
    --trust-remote-code \
    --kv-transfer-config \
    '{"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":"1e9","kv_port":"14580","kv_connector_extra_config":{"proxy_ip":"'"$VLLM_HOST_IP"'","proxy_port":"'"$PROXY_DISCOVERY_PORT"'","http_ip":"'"$VLLM_HOST_IP"'","http_port":"8200","send_type":"PUT"}}' &

# wait until prefill and decode instances are ready
wait_for_server 8100
wait_for_server 8200

# Give instances a few seconds to register with the xpyd proxy via
# their periodic ZMQ pings (default interval = 3 s).
echo "Waiting for service-discovery registration..."
sleep 8

# serve two example requests via the xpyd proxy (HTTP port 10001)
output1=$(curl -X POST -s --max-time 120 http://localhost:${PROXY_HTTP_PORT}/v1/completions \
-H "Content-Type: application/json" \
-d '{
"model": "'"$MODEL_NAME"'",
"prompt": "San Francisco is a",
"max_tokens": 10,
"temperature": 0
}')

output2=$(curl -X POST -s --max-time 120 http://localhost:${PROXY_HTTP_PORT}/v1/completions \
-H "Content-Type: application/json" \
-d '{
"model": "'"$MODEL_NAME"'",
"prompt": "Santa Clara is a",
"max_tokens": 10,
"temperature": 0
}')

# curl -X POST -s --max-time 120 http://localhost:18001/v1/completions \
# -H "Content-Type: application/json" \
# -d '{
# "model": "'"meta-llama/Meta-Llama-3.1-8B-Instruct"'",
# "prompt": "Santa Clara is a",
# "max_tokens": 10,
# "temperature": 0
# }'

# Print the outputs of the curl requests
echo ""
echo "Output of first request: $output1"
echo "Output of second request: $output2"

echo "🎉🎉 Successfully finished 2 test requests! 🎉🎉"
echo ""
echo "Servers still running. Send more requests:"
echo "  curl -X POST http://localhost:${PROXY_HTTP_PORT}/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"${MODEL_NAME}\",\"prompt\":\"Your prompt here\",\"max_tokens\":20,\"temperature\":0}'"
echo "Press Ctrl+C to stop all servers."
wait
