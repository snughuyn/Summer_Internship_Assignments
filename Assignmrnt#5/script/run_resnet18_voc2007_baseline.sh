#!/usr/bin/env bash
#
# Reproduce the ResNet-18 benchmark reported by loolzaaa/faster-rcnn-pytorch:
# Pascal VOC 2007 trainval -> test, batch size 2, 8 epochs, SGD, LR 1e-3,
# LR decay at epoch 5, ROI Pool, and torchvision (RGB) pretrained weights.
#
# Usage:
#   bash script/run_resnet18_voc2007_baseline.sh all
#   bash script/run_resnet18_voc2007_baseline.sh train
#   bash script/run_resnet18_voc2007_baseline.sh test [checkpoint_epoch]
#
# Run this after activating the environment in which this repository was set up.
# PYTHON_BIN, SESSION, SAVE_DIR, RESULTS_ROOT, and DEVICE may be overridden:
#   DEVICE=1 SESSION=2 bash script/run_resnet18_voc2007_baseline.sh all

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

MODE="${1:-all}"
CHECKPOINT_EPOCH="${2:-8}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SESSION="${SESSION:-1}"
SAVE_DIR="${SAVE_DIR:-models}"
DEVICE="${DEVICE:-0}"
RESULTS_ROOT="${RESULTS_ROOT:-results}"
RUN_TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULT_DIR="${RESULTS_ROOT}/resnet18_voc2007/session_${SESSION}_epoch_${CHECKPOINT_EPOCH}_${RUN_TIMESTAMP}"

BACKBONE="resnet18"
TRAIN_DATASET="voc_2007_trainval"
TEST_DATASET="voc_2007_test"
TOTAL_EPOCHS=8
BATCH_SIZE=2
LEARNING_RATE=0.003
LR_DECAY_STEP=6
LR_DECAY_GAMMA=0.1

# The repository's ResNet-18 file is a torchvision/PyTorch RGB checkpoint.
IMAGE_PARAMS=(
  "color_mode=RGB"
  "image_range=1"
  "mean=[0.485,0.456,0.406]"
  "std=[0.229,0.224,0.225]"
)

if [[ "${MODE}" != "all" && "${MODE}" != "train" && "${MODE}" != "test" ]]; then
  echo "Usage: $0 {all|train|test} [checkpoint_epoch]" >&2
  exit 2
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  echo "Activate the prepared environment or set PYTHON_BIN." >&2
  exit 1
fi

if [[ ! -f "data/pretrained_model/resnet18.pth" ]]; then
  echo "Missing pretrained weights: data/pretrained_model/resnet18.pth" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${DEVICE}"
mkdir -p "${RESULT_DIR}"

train() {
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
    --cuda \
    --vis-off \
    --add_params "${IMAGE_PARAMS[@]}" \
    2>&1 | tee "${RESULT_DIR}/train.log"
}

test_model() {
  local model_root
  if [[ "${SAVE_DIR}" = /* ]]; then
    model_root="${SAVE_DIR}"
  else
    model_root="data/${SAVE_DIR}"
  fi
  local checkpoint="${model_root}/${BACKBONE}/voc_2007/frcnn_${SESSION}_${CHECKPOINT_EPOCH}.pth"
  if [[ ! -f "${checkpoint}" ]]; then
    echo "Missing trained checkpoint: ${checkpoint}" >&2
    exit 1
  fi

  "${PYTHON_BIN}" script/save_experiment_metadata.py \
    --output "${RESULT_DIR}/experiment.json" \
    --checkpoint "${checkpoint}" \
    --pretrained "data/pretrained_model/resnet18.pth" \
    --session "${SESSION}" \
    --epoch "${CHECKPOINT_EPOCH}" \
    --device "${DEVICE}" \
    --train-dataset "${TRAIN_DATASET}" \
    --test-dataset "${TEST_DATASET}" \
    --batch-size "${BATCH_SIZE}" \
    --total-epochs "${TOTAL_EPOCHS}" \
    --learning-rate "${LEARNING_RATE}" \
    --lr-decay-step "${LR_DECAY_STEP}" \
    --lr-decay-gamma "${LR_DECAY_GAMMA}"

  "${PYTHON_BIN}" run.py test \
    --net "${BACKBONE}" \
    --dataset "${TEST_DATASET}" \
    --session "${SESSION}" \
    --epoch "${CHECKPOINT_EPOCH}" \
    --load_dir "${SAVE_DIR}" \
    --cuda \
    --add_params "${IMAGE_PARAMS[@]}" "result_dir=${RESULT_DIR}" \
    2>&1 | tee "${RESULT_DIR}/test.log"

  echo "Saved test results to: ${RESULT_DIR}"
}

if [[ "${MODE}" == "train" || "${MODE}" == "all" ]]; then
  train
fi

if [[ "${MODE}" == "test" || "${MODE}" == "all" ]]; then
  test_model
fi
