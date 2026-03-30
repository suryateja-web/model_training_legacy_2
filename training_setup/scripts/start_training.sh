#!/usr/bin/env bash
set -euo pipefail

# Standardized training launcher.
# Override any setting via env vars, e.g.:
# RUN_NAME=my_run EPOCHS=50 BATCH=8 DEVICE=0 LOG_VISUALS=1 ./scripts/start_training.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_PATH="${VENV_PATH:-${ROOT_DIR}/.venv311}"
if [[ ! -f "${VENV_PATH}/bin/activate" ]]; then
  echo "[start_training] ERROR: venv not found at ${VENV_PATH}"
  echo "[start_training] Set VENV_PATH to your venv directory."
  exit 1
fi
source "${VENV_PATH}/bin/activate"

# Tracking defaults
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-bgmi_hud_training}"
export WANDB_PROJECT="${WANDB_PROJECT:-bgmi_hud_training}"
export MLFLOW_DISABLE_TRACING="${MLFLOW_DISABLE_TRACING:-1}"

# Training defaults
DATA_YAML="${DATA_YAML:-/home/ec2-user/model_training/datasets/bgmi_ls_2026-02-12/data.yaml}"
MODEL_PATH="${MODEL_PATH:-yolo11n.pt}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-16}"
IMG_SIZE="${IMG_SIZE:-640}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-4}"
PROJECT_DIR="${PROJECT_DIR:-runs/rooter}"
RUN_NAME="${RUN_NAME:-final_training_rooter}"
UI_AUG="${UI_AUG:-1}"
LOG_VISUALS="${LOG_VISUALS:-1}"
LOG_VISUALS_EVERY="${LOG_VISUALS_EVERY:-1}"
VISUALS_CLASS_GROUP="${VISUALS_CLASS_GROUP:-all}"
VISUALS_LINE_WIDTH="${VISUALS_LINE_WIDTH:-1}"
VISUALS_HIDE_LABELS="${VISUALS_HIDE_LABELS:-1}"
RESUME="${RESUME:-0}"
STOP_FILE="${STOP_FILE:-/tmp/stop_training}"

echo "[start_training] Using:"
echo "  DATA_YAML=${DATA_YAML}"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  EPOCHS=${EPOCHS}  BATCH=${BATCH}  IMG_SIZE=${IMG_SIZE}  DEVICE=${DEVICE}  WORKERS=${WORKERS}"
echo "  PROJECT_DIR=${PROJECT_DIR}  RUN_NAME=${RUN_NAME}"
echo "  MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI}"
echo "  MLFLOW_EXPERIMENT_NAME=${MLFLOW_EXPERIMENT_NAME}"
echo "  WANDB_PROJECT=${WANDB_PROJECT}"
echo "  MLFLOW_DISABLE_TRACING=${MLFLOW_DISABLE_TRACING}"
echo "  UI_AUG=${UI_AUG}  LOG_VISUALS=${LOG_VISUALS}  LOG_VISUALS_EVERY=${LOG_VISUALS_EVERY}"
echo "  RESUME=${RESUME}  STOP_FILE=${STOP_FILE}"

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
