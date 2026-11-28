#!/usr/bin/env bash
#
# Test the retained best model:
# VOC2007+2012 trainval -> VOC2007 test, ResNet-18, epoch 10.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-0}"
CHECKPOINT="data/models/final/resnet18_voc0712_20260729T090817Z/resnet18/voc_0712/frcnn_1_10.pth"
RESULT_DIR="results/best_model_test"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Missing best checkpoint: ${CHECKPOINT}" >&2
  exit 1
fi
if [[ ! -f data/VOCdevkit/VOC2007/ImageSets/Main/test.txt ]]; then
  echo "Missing VOC2007 test dataset." >&2
  exit 1
fi

mkdir -p "${RESULT_DIR}"
export CUDA_VISIBLE_DEVICES="${DEVICE}"

"${PYTHON_BIN}" run.py test \
  --net resnet18 \
  --dataset voc_2007_test \
  --session 1 \
  --epoch 10 \
  --load_dir models/final/resnet18_voc0712_20260729T090817Z \
  --cuda \
  --add_params \
    "color_mode=RGB" \
    "image_range=1" \
    "mean=[0.485,0.456,0.406]" \
    "std=[0.229,0.224,0.225]" \
    "model_dataset=voc_0712" \
    "result_dir=${RESULT_DIR}" \
  2>&1 | tee "${RESULT_DIR}/test.log"

echo "Expected VOC2007 mAP: approximately 69.1184%"
echo "Saved new test outputs to: ${RESULT_DIR}"
