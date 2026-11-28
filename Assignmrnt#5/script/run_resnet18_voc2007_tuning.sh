#!/usr/bin/env bash
#
# Train on VOC2007 train and evaluate on VOC2007 val.
# Every non-baseline trial changes exactly one hyperparameter from the baseline.
#
# Usage:
#   bash script/run_resnet18_voc2007_tuning.sh baseline
#   bash script/run_resnet18_voc2007_tuning.sh <trial> <parameter> <value>
#
# Parameters:
#   learning_rate, lr_decay_step, lr_decay_gamma, batch_size, total_epochs
#
# Examples:
#   bash script/run_resnet18_voc2007_tuning.sh lr_3e-4 learning_rate 0.0003
#   bash script/run_resnet18_voc2007_tuning.sh decay_step_6 lr_decay_step 6

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

TRIAL_NAME="${1:-}"
VARIED_PARAMETER="${2:-none}"
VARIED_VALUE="${3:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-0}"
SESSION="${SESSION:-1}"
SEED="${SEED:-1337}"
RESULTS_ROOT="${RESULTS_ROOT:-results/tuning}"
EVAL_EPOCH_CURVE="${EVAL_EPOCH_CURVE:-1}"

if [[ -z "${TRIAL_NAME}" ]]; then
  echo "Usage: $0 baseline | <trial> <parameter> <value>" >&2
  exit 2
fi
if [[ ! "${TRIAL_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "Trial names may contain only letters, numbers, underscores, and hyphens." >&2
  exit 2
fi
if [[ "${TRIAL_NAME}" == "baseline" && "$#" -ne 1 ]]; then
  echo "Usage for baseline: $0 baseline" >&2
  exit 2
fi
if [[ "${TRIAL_NAME}" != "baseline" && "$#" -ne 3 ]]; then
  echo "Usage for a trial: $0 <trial> <parameter> <value>" >&2
  exit 2
fi

# Fixed reference configuration. A trial may replace one and only one value.
LEARNING_RATE=0.003
LR_DECAY_STEP=6
LR_DECAY_GAMMA=0.1
BATCH_SIZE=1
TOTAL_EPOCHS=10

if [[ "${TRIAL_NAME}" == "baseline" ]]; then
  if [[ "${VARIED_PARAMETER}" != "none" || -n "${VARIED_VALUE}" ]]; then
    echo "The baseline trial does not accept a parameter override." >&2
    exit 2
  fi
else
  if [[ -z "${VARIED_VALUE}" ]]; then
    echo "A non-baseline trial requires exactly one parameter and value." >&2
    exit 2
  fi
  case "${VARIED_PARAMETER}" in
    learning_rate) LEARNING_RATE="${VARIED_VALUE}" ;;
    lr_decay_step) LR_DECAY_STEP="${VARIED_VALUE}" ;;
    lr_decay_gamma) LR_DECAY_GAMMA="${VARIED_VALUE}" ;;
    batch_size) BATCH_SIZE="${VARIED_VALUE}" ;;
    total_epochs) TOTAL_EPOCHS="${VARIED_VALUE}" ;;
    *)
      echo "Unsupported parameter: ${VARIED_PARAMETER}" >&2
      exit 2
      ;;
  esac
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "data/pretrained_model/resnet18.pth" ]]; then
  echo "Missing pretrained weights: data/pretrained_model/resnet18.pth" >&2
  exit 1
fi

BACKBONE="resnet18"
TRAIN_DATASET="voc_2007_train"
VAL_DATASET="voc_2007_val"
RUN_TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SAVE_DIR="models/tuning/${TRIAL_NAME}_${RUN_TIMESTAMP}"
MODEL_DIR="data/${SAVE_DIR}/${BACKBONE}/voc_2007"
CHECKPOINT="${MODEL_DIR}/frcnn_${SESSION}_${TOTAL_EPOCHS}.pth"
RESULT_DIR="${RESULTS_ROOT}/${TRIAL_NAME}_${RUN_TIMESTAMP}"
IMAGE_PARAMS=(
  "color_mode=RGB"
  "image_range=1"
  "mean=[0.485,0.456,0.406]"
  "std=[0.229,0.224,0.225]"
)

mkdir -p "${RESULT_DIR}"
export CUDA_VISIBLE_DEVICES="${DEVICE}"

echo "Trial: ${TRIAL_NAME}"
echo "Changed from baseline: ${VARIED_PARAMETER}=${VARIED_VALUE:-unchanged}"
echo "Training: ${TRAIN_DATASET}; validation: ${VAL_DATASET}"

"${PYTHON_BIN}" run.py train \
  --net "${BACKBONE}" \
  --dataset "${TRAIN_DATASET}" \
  --session "${SESSION}" \
  --batch_size "${BATCH_SIZE}" \
  --learning_rate "${LEARNING_RATE}" \
  --optimizer sgd \
  --lr_decay_step "${LR_DECAY_STEP}" \
  --lr_decay_gamma "${LR_DECAY_GAMMA}" \
  --total_epoch "${TOTAL_EPOCHS}" \
  --save_dir "${SAVE_DIR}" \
  --seed "${SEED}" \
  --cuda \
  --vis-off \
  --add_params "${IMAGE_PARAMS[@]}" \
  2>&1 | tee "${RESULT_DIR}/train.log"

"${PYTHON_BIN}" script/save_experiment_metadata.py \
  --output "${RESULT_DIR}/experiment.json" \
  --checkpoint "${CHECKPOINT}" \
  --pretrained "data/pretrained_model/resnet18.pth" \
  --session "${SESSION}" \
  --epoch "${TOTAL_EPOCHS}" \
  --device "${DEVICE}" \
  --train-dataset "${TRAIN_DATASET}" \
  --test-dataset "${VAL_DATASET}" \
  --batch-size "${BATCH_SIZE}" \
  --total-epochs "${TOTAL_EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --lr-decay-step "${LR_DECAY_STEP}" \
  --lr-decay-gamma "${LR_DECAY_GAMMA}" \
  --trial-name "${TRIAL_NAME}" \
  --varied-parameter "${VARIED_PARAMETER}" \
  --seed "${SEED}"

"${PYTHON_BIN}" run.py test \
  --net "${BACKBONE}" \
  --dataset "${VAL_DATASET}" \
  --session "${SESSION}" \
  --epoch "${TOTAL_EPOCHS}" \
  --load_dir "${SAVE_DIR}" \
  --cuda \
  --add_params "${IMAGE_PARAMS[@]}" "result_dir=${RESULT_DIR}" \
  2>&1 | tee "${RESULT_DIR}/val.log"

if [[ "${EVAL_EPOCH_CURVE}" == "1" ]]; then
  "${PYTHON_BIN}" -u script/evaluate_epoch_curve.py \
    --result-dir "${RESULT_DIR}" \
    --python-bin "${PYTHON_BIN}"
fi

MPLCONFIGDIR=/tmp/matplotlib-faster-rcnn \
  "${PYTHON_BIN}" script/plot_tuning_curves.py --root "${RESULTS_ROOT}"

echo "Saved tuning result to: ${RESULT_DIR}"
