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

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker CLI not found on PATH. On hosts without Docker-in-Docker, start vLLM directly inside a prebuilt vLLM image with the same model, served name (${SERVED_NAME}), and port (${PORT})." >&2
  exit 127
fi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is unreachable; refusing to proceed before container operations or creating ${HF_HOME}." >&2
  exit 1
fi

if ! existing_containers="$(docker ps -a --format '{{.Names}}')"; then
  echo "ERROR: failed to list existing Docker containers; refusing to proceed before creating ${HF_HOME} or starting ${CONTAINER_NAME}." >&2
  exit 1
fi

if grep -Fqx -- "${CONTAINER_NAME}" <<< "${existing_containers}"; then
  echo "ERROR: container ${CONTAINER_NAME} already exists (running or stopped). Refusing to remove it automatically; choose another VLLM_CONTAINER_NAME or remove it manually after review." >&2
  exit 1
fi

OFFLINE_MODE="${VLLM_OFFLINE:-${HF_HUB_OFFLINE:-0}}"
DOCKER_RUN_FLAGS=()
if [[ "${OFFLINE_MODE}" == "1" ]]; then
  if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: offline mode enabled (VLLM_OFFLINE/HF_HUB_OFFLINE=1), but local image ${IMAGE} is missing; refusing to pull automatically." >&2
    exit 1
  fi
  DOCKER_RUN_FLAGS+=(--pull=never -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1)
fi

mkdir -p "${HF_HOME}"

echo "Starting ${IMAGE} (${MODEL}) on port ${PORT}..."
docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc host \
  -p "${BIND_HOST}:${PORT}:8000" \
  -v "${HF_HOME}:/root/.cache/huggingface" \
  ${DOCKER_RUN_FLAGS[@]+"${DOCKER_RUN_FLAGS[@]}"} \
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
