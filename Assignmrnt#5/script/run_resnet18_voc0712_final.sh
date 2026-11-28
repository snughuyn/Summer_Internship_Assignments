#!/usr/bin/env bash
#
# Standard VOC07+12 protocol:
# train on VOC2007 trainval + VOC2012 trainval, evaluate on VOC2007 test.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-0}"
SESSION="${SESSION:-1}"
SEED="${SEED:-1337}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
RUN_TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SAVE_DIR="models/final/resnet18_voc0712_${RUN_TIMESTAMP}"
RESULT_DIR="results/final/resnet18_voc0712_epoch_${TOTAL_EPOCHS}_${RUN_TIMESTAMP}"

BACKBONE="resnet18"
TRAIN_DATASET="voc_0712_trainval"
TEST_DATASET="voc_2007_test"
MODEL_DATASET="voc_0712"
BATCH_SIZE="${BATCH_SIZE:-1}"
LEARNING_RATE="${LEARNING_RATE:-0.003}"
LR_DECAY_STEP="${LR_DECAY_STEP:-5}"
LR_DECAY_GAMMA="${LR_DECAY_GAMMA:-0.1}"
CHECKPOINT="data/${SAVE_DIR}/${BACKBONE}/${MODEL_DATASET}/frcnn_${SESSION}_${TOTAL_EPOCHS}.pth"
IMAGE_PARAMS=(
  "color_mode=RGB"
  "image_range=1"
  "mean=[0.485,0.456,0.406]"
  "std=[0.229,0.224,0.225]"
)

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f data/pretrained_model/resnet18.pth ]]; then
  echo "Missing pretrained weights: data/pretrained_model/resnet18.pth" >&2
  exit 1
fi

mkdir -p "${RESULT_DIR}"
export CUDA_VISIBLE_DEVICES="${DEVICE}"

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
  --num_workers "${NUM_WORKERS}" \
  --cuda \
  --vis-off \
  --add_params "${IMAGE_PARAMS[@]}" \
  2>&1 | tee "${RESULT_DIR}/train.log"

"${PYTHON_BIN}" script/save_experiment_metadata.py \
  --output "${RESULT_DIR}/experiment.json" \
  --checkpoint "${CHECKPOINT}" \
  --pretrained data/pretrained_model/resnet18.pth \
  --session "${SESSION}" \
  --epoch "${TOTAL_EPOCHS}" \
  --device "${DEVICE}" \
  --train-dataset "${TRAIN_DATASET}" \
  --test-dataset "${TEST_DATASET}" \
  --batch-size "${BATCH_SIZE}" \
  --total-epochs "${TOTAL_EPOCHS}" \
  --learning-rate "${LEARNING_RATE}" \
  --lr-decay-step "${LR_DECAY_STEP}" \
  --lr-decay-gamma "${LR_DECAY_GAMMA}" \
  --trial-name final_voc0712_trainval_voc07_test \
  --varied-parameter none \
  --seed "${SEED}" \
  --num-workers "${NUM_WORKERS}"

"${PYTHON_BIN}" run.py test \
  --net "${BACKBONE}" \
  --dataset "${TEST_DATASET}" \
  --session "${SESSION}" \
  --epoch "${TOTAL_EPOCHS}" \
  --load_dir "${SAVE_DIR}" \
  --cuda \
  --add_params "${IMAGE_PARAMS[@]}" \
    "model_dataset=${MODEL_DATASET}" \
    "result_dir=${RESULT_DIR}" \
  2>&1 | tee "${RESULT_DIR}/test.log"

MPLCONFIGDIR=/tmp/matplotlib-faster-rcnn \
  "${PYTHON_BIN}" script/plot_tuning_curves.py --root "$(dirname "${RESULT_DIR}")"

echo "Saved VOC07+12 experiment to: ${RESULT_DIR}"
