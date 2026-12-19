#!/usr/bin/env bash
# Generic Linux / ARM64 / x86_64 edge inference launcher for Qwen4-8.8B-A2.7B-Edge-VL-GGUF
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/models/qwen4-8.8b-a2.7b-edge-vl}"
SERVER_BIN="${SERVER_BIN:-llama-server}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-16384}"
THREADS="${THREADS:-4}"
THREADS_BATCH="${THREADS_BATCH:-${THREADS}}"
PARALLEL="${PARALLEL:-1}"
NGL="${NGL:-0}"
ENABLE_VISION="${ENABLE_VISION:-1}"
USE_NPU_VISION="${USE_NPU_VISION:-1}"
IMAGE_MIN_TOKENS="${IMAGE_MIN_TOKENS:-128}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-384}"

MODEL_FILE="${MODEL_DIR}/Qwen4-8.8B-A2.7B-Edge-VL-Q40Mix.gguf"
MMPROJ_FILE="${MODEL_DIR}/mmproj-Qwen4-Edge-VL-F16.gguf"
ENGRAM_FILE="${MODEL_DIR}/engram-Qwen4-Edge-VL-Q4_0.gguf_file"
RKNN_VIT_FILE="${MODEL_DIR}/npu_rk3588/qwen4_vit_512_fp16.rknn"

EXTRA_ARGS=()
if [[ -f "${ENGRAM_FILE}" ]]; then
  EXTRA_ARGS+=(--ple "${ENGRAM_FILE}" --load-mode mmap --lazy-mode on)
else
  EXTRA_ARGS+=(--load-mode mmap)
fi
if [[ "${ENABLE_VISION}" == "1" && -f "${MMPROJ_FILE}" ]]; then
  EXTRA_ARGS+=(--mmproj "${MMPROJ_FILE}" --image-min-tokens "${IMAGE_MIN_TOKENS}" --image-max-tokens "${IMAGE_MAX_TOKENS}")
  if [[ "${USE_NPU_VISION}" == "1" && -f "${RKNN_VIT_FILE}" ]]; then
    export MTMD_RKNN_MODEL="${RKNN_VIT_FILE}"
    export MTMD_RKNN_IMG_SIZE="${MTMD_RKNN_IMG_SIZE:-512}"
  fi
fi
if [[ -d "${REPO_ROOT}/webui" ]]; then
  EXTRA_ARGS+=(--path "${REPO_ROOT}/webui")
fi

exec "${SERVER_BIN}" \
  --model "${MODEL_FILE}" \
  --alias "qwen4-8.8b-a2.7b-edge-vl" \
  "${EXTRA_ARGS[@]}" \
  -ngl "${NGL}" \
  -t "${THREADS}" -tb "${THREADS_BATCH}" \
  -np "${PARALLEL}" \
  --fit off \
  -c "${CTX_SIZE}" \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  --host "${HOST}" \
  --port "${PORT}" \
  --reuse-port
