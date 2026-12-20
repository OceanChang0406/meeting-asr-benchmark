#!/usr/bin/env bash
set -euo pipefail

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:cohere-asr-v2}"
MODEL="${VLLM_MODEL:-CohereLabs/cohere-transcribe-2.0-vllm}"
SERVED_NAME="${VLLM_SERVED_NAME:-cohere}"
CONTAINER_NAME="${VLLM_CONTAINER_NAME:-cohere-asr-vllm}"
PORT="${VLLM_PORT:-8000}"
BIND_HOST="${VLLM_BIND_HOST:-127.0.0.1}"
PROBE_HOST="${VLLM_PROBE_HOST:-127.0.0.1}"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.85}"
MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-256}"
MAX_BATCHED_TOKENS="${VLLM_MAX_BATCHED_TOKENS:-16384}"
HF_HOME="${HF_HOME:-/vault/hf_cache}"
WAIT_TIMEOUT_SEC="${VLLM_WAIT_TIMEOUT_SEC:-300}"
WAIT_POLL_INTERVAL_SEC="${VLLM_WAIT_POLL_INTERVAL_SEC:-3}"
REQUIRE_CUDA="${REQUIRE_CUDA:-1}"
ENV_CHECK_OUT="${VLLM_ENV_CHECK_OUT:-/tmp/vllm_env_check.json}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: neither python nor python3 found on PATH for CUDA pre-flight check" >&2
  exit 127
fi

CHECK_ENV_ARGS=(--out "${ENV_CHECK_OUT}")
if [[ "${REQUIRE_CUDA}" == "1" ]]; then
  CHECK_ENV_ARGS+=(--require-cuda)
fi
"${PYTHON_BIN}" "${SCRIPT_DIR}/check_env.py" "${CHECK_ENV_ARGS[@]}"

mkdir -p "${HF_HOME}"

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Removing existing container ${CONTAINER_NAME}..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

echo "Starting ${IMAGE} (${MODEL}) on port ${PORT}..."
docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc host \
  -p "${BIND_HOST}:${PORT}:8000" \
  -v "${HF_HOME}:/root/.cache/huggingface" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 \
  -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  "${IMAGE}" "${MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}"

echo "Waiting for http://${PROBE_HOST}:${PORT}/health (timeout=${WAIT_TIMEOUT_SEC}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT_SEC))
check_models_json() {
  "${PYTHON_BIN}" -c '
import json, sys
try:
    payload = json.load(sys.stdin)
except Exception:
    sys.exit(1)
ids = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
sys.exit(0 if sys.argv[1] in ids else 1)
' "${SERVED_NAME}"
}

while true; do
  running_state="$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null || echo "false")"
  if [[ "${running_state}" != "true" ]]; then
    echo "ERROR: container ${CONTAINER_NAME} stopped unexpectedly." >&2
    docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
    exit 1
  fi
  if curl -sf "http://${PROBE_HOST}:${PORT}/health" >/dev/null 2>&1 \
    && curl -sf "http://${PROBE_HOST}:${PORT}/v1/models" | check_models_json; then
    break
  fi
  if (( SECONDS >= deadline )); then
    echo "ERROR: vLLM server failed health check within ${WAIT_TIMEOUT_SEC}s" >&2
    docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
    exit 1
  fi
  sleep "${WAIT_POLL_INTERVAL_SEC}"
done

echo "vLLM Cohere ASR server is READY at http://${PROBE_HOST}:${PORT}"
