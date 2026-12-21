#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <persistent_result_dir> <command...>" >&2
  exit 2
fi

RESULT_DIR="$1"
shift

export HF_HOME="${HF_HOME:-/vault/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# Keep preflight diagnostics even if CUDA is unavailable.
mkdir -p "${RESULT_DIR}"

START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
STATUS_FILE="${RESULT_DIR}/run_status.json"
LOG_FILE="${RESULT_DIR}/run.log"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"

cleanup() {
  local exit_code=$?
  set +e
  local end_utc
  end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  local json_py="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
  if [[ -n "${json_py}" ]]; then
    "${json_py}" -c '
import json, pathlib, sys
payload = {
    "started_utc": sys.argv[2],
    "finished_utc": sys.argv[3],
    "exit_code": int(sys.argv[4]),
    "result_dir": sys.argv[5],
    "hf_home": sys.argv[6],
}
pathlib.Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
' "${STATUS_FILE}" "${START_UTC}" "${end_utc}" "${exit_code}" "${RESULT_DIR}" "${HF_HOME}"
  fi
  sync || true
  if [[ "${AUTO_SHUTDOWN:-0}" == "1" ]]; then
    if [[ "${DRY_RUN_SHUTDOWN:-0}" == "1" ]]; then
      echo "DRY_RUN_SHUTDOWN=1: reports flushed to ${STATUS_FILE}; would invoke gputw-shutdown." | tee -a "${LOG_FILE}" || true
    elif command -v gputw-shutdown >/dev/null 2>&1; then
      echo "Reports saved to ${STATUS_FILE}; invoking gputw-shutdown..." | tee -a "${LOG_FILE}" || true
      sync || true
      gputw-shutdown
    else
      echo "AUTO_SHUTDOWN=1 set, but gputw-shutdown binary not found." | tee -a "${LOG_FILE}" || true
    fi
  fi
}

trap cleanup EXIT

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: neither python nor python3 found on PATH" >&2
  exit 127
fi
CHECK_ENV_ARGS=(--out "${RESULT_DIR}/env_check.json")
if [[ "${REQUIRE_CUDA:-1}" == "1" ]]; then
  CHECK_ENV_ARGS+=(--require-cuda)
fi
"${PYTHON_BIN}" "${REPO_ROOT}/deploy/cuda/check_env.py" "${CHECK_ENV_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
mkdir -p "${HF_HOME}"
"$@" 2>&1 | tee -a "${LOG_FILE}"
