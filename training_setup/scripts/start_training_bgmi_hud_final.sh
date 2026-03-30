#!/usr/bin/env bash
set -euo pipefail

# Training launcher for BGMI HUD final_dataset
# Mirrors start_training_bgmi_hud_latest.sh with configurable MLflow host/port

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_PATH="${VENV_PATH:-${ROOT_DIR}/.venv311}"
if [[ ! -f "${VENV_PATH}/bin/activate" ]]; then
  echo "[start_training_bgmi_hud_final] ERROR: venv not found at ${VENV_PATH}"
  echo "[start_training_bgmi_hud_final] Set VENV_PATH to your venv directory."
  exit 1
fi
source "${VENV_PATH}/bin/activate"

# MLflow server + tracking defaults
START_MLFLOW_SERVER="${START_MLFLOW_SERVER:-0}"
MLFLOW_BACKEND_STORE="${MLFLOW_BACKEND_STORE:-${ROOT_DIR}/runs/mlflow}"
MLFLOW_SERVER_HOST="${MLFLOW_SERVER_HOST:-0.0.0.0}"
MLFLOW_TRACKING_HOST="${MLFLOW_TRACKING_HOST:-127.0.0.1}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"
MLFLOW_LOG="${MLFLOW_LOG:-${ROOT_DIR}/mlflow_server.log}"

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://${MLFLOW_TRACKING_HOST}:${MLFLOW_PORT}}"
export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-bgmi_hud_final_yolo11n}"
export WANDB_PROJECT="${WANDB_PROJECT:-bgmi_hud_final_yolo11n}"
export MLFLOW_DISABLE_TRACING="${MLFLOW_DISABLE_TRACING:-1}"

if [[ "${START_MLFLOW_SERVER}" == "1" ]]; then
  if ! ss -ltn 2>/dev/null | grep -q ":${MLFLOW_PORT} "; then
    echo "[start_training_bgmi_hud_final] Starting MLflow server..."
    nohup mlflow server \
      --backend-store-uri "${MLFLOW_BACKEND_STORE}" \
      --host "${MLFLOW_SERVER_HOST}" --port "${MLFLOW_PORT}" \
      > "${MLFLOW_LOG}" 2>&1 &
    sleep 2
  else
    echo "[start_training_bgmi_hud_final] MLflow server already running on port ${MLFLOW_PORT}."
  fi
fi

# Training defaults
DATA_YAML="${DATA_YAML:-/home/ec2-user/model_training/final_dataset/data.yaml}"
MODEL_PATH="${MODEL_PATH:-yolo11n.pt}"
EPOCHS="${EPOCHS:-500}"
BATCH="${BATCH:-16}"
IMG_SIZE="${IMG_SIZE:-640}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-4}"
PROJECT_DIR="${PROJECT_DIR:-runs/bgmi_hud_final}"
RUN_NAME="${RUN_NAME:-bgmi_hud_final_v1}"
UI_AUG="${UI_AUG:-1}"
LOG_VISUALS="${LOG_VISUALS:-1}"
LOG_VISUALS_EVERY="${LOG_VISUALS_EVERY:-2}"
VISUALS_PER_CLASS_COUNT="${VISUALS_PER_CLASS_COUNT:-5}"
VISUALS_PRED_CONF="${VISUALS_PRED_CONF:-0.01}"
VISUALS_CLASS_GROUP="${VISUALS_CLASS_GROUP:-all}"
VISUALS_LINE_WIDTH="${VISUALS_LINE_WIDTH:-1}"
VISUALS_HIDE_LABELS="${VISUALS_HIDE_LABELS:-1}"
RESUME="${RESUME:-auto}"
STOP_FILE="${STOP_FILE:-/tmp/stop_training}"
CLEAN_OLD="${CLEAN_OLD:-1}"

RUN_DIR="${ROOT_DIR}/${PROJECT_DIR}/${RUN_NAME}"
LAST_WEIGHTS="${RUN_DIR}/weights/last.pt"

if [[ -f "${STOP_FILE}" ]]; then
  rm -f "${STOP_FILE}"
fi

if [[ "${RESUME}" == "auto" ]]; then
  if [[ -f "${LAST_WEIGHTS}" ]]; then
    RESUME="1"
    MODEL_PATH="${LAST_WEIGHTS}"
  else
    RESUME="0"
  fi
fi

if [[ "${RESUME}" == "0" && "${CLEAN_OLD}" == "1" && -d "${RUN_DIR}" ]]; then
  TS="$(date +%Y%m%d_%H%M%S)"
  mv "${RUN_DIR}" "${RUN_DIR}_archived_${TS}"
fi

echo "[start_training_bgmi_hud_final] Using:"
echo "  DATA_YAML=${DATA_YAML}"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  EPOCHS=${EPOCHS}  BATCH=${BATCH}  IMG_SIZE=${IMG_SIZE}  DEVICE=${DEVICE}  WORKERS=${WORKERS}"
echo "  PROJECT_DIR=${PROJECT_DIR}  RUN_NAME=${RUN_NAME}"
echo "  MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI}"
echo "  MLFLOW_EXPERIMENT_NAME=${MLFLOW_EXPERIMENT_NAME}"
echo "  WANDB_PROJECT=${WANDB_PROJECT}"
echo "  MLFLOW_DISABLE_TRACING=${MLFLOW_DISABLE_TRACING}"
echo "  UI_AUG=${UI_AUG}  LOG_VISUALS=${LOG_VISUALS}  LOG_VISUALS_EVERY=${LOG_VISUALS_EVERY}"
echo "  VISUALS_PER_CLASS_COUNT=${VISUALS_PER_CLASS_COUNT}"
echo "  VISUALS_PRED_CONF=${VISUALS_PRED_CONF}"
echo "  RESUME=${RESUME}  STOP_FILE=${STOP_FILE}  CLEAN_OLD=${CLEAN_OLD}"

test -f "${DATA_YAML}" || { echo "[start_training_bgmi_hud_final] ERROR: DATA_YAML not found: ${DATA_YAML}"; exit 1; }

cd "${ROOT_DIR}"

ARGS=(
  --data "${DATA_YAML}"
  --model "${MODEL_PATH}"
  --epochs "${EPOCHS}"
  --batch "${BATCH}"
  --imgsz "${IMG_SIZE}"
  --device "${DEVICE}"
  --workers "${WORKERS}"
  --project "${PROJECT_DIR}"
  --name "${RUN_NAME}"
  --stop-file "${STOP_FILE}"
  --exist-ok
)

if [[ "${UI_AUG}" == "1" ]]; then
  ARGS+=(--ui-aug)
fi

if [[ "${LOG_VISUALS}" == "1" ]]; then
  ARGS+=(
    --log-visuals
    --log-visuals-every "${LOG_VISUALS_EVERY}"
    --visuals-per-class-count "${VISUALS_PER_CLASS_COUNT}"
    --visuals-pred-conf "${VISUALS_PRED_CONF}"
    --visuals-class-group "${VISUALS_CLASS_GROUP}"
    --visuals-line-width "${VISUALS_LINE_WIDTH}"
  )
  if [[ "${VISUALS_HIDE_LABELS}" == "1" ]]; then
    ARGS+=(--visuals-hide-labels)
  fi
else
  ARGS+=(--no-log-visuals)
fi

if [[ "${RESUME}" == "1" ]]; then
  ARGS+=(--resume)
fi

python scripts/train.py "${ARGS[@]}"
