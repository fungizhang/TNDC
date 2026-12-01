#!/usr/bin/env bash
# Run TNDC on mini-WebVision with 5 seeds, one per GPU.
#
# Usage:
#   bash run_webvision_5seeds.sh
#
# Adjust GPUS / paths below to your environment.
set -euo pipefail

# -- config ------------------------------------------------------------
WEBVISION_ROOT="/mnt/zfj/dataset/others"
MLLM_PATH="/mnt/zfj/dataset/models/Qwen2.5-VL-7B-Instruct"
SEEDS=(42 123 2024 7 999)
GPUS=(0 1 2 3 4)             # one GPU per seed; assumes >= 5 free GPUs
TAG="main"
LOG_DIR="./tndc_outputs/logs"
# ----------------------------------------------------------------------

mkdir -p "$LOG_DIR"
pids=()

for i in "${!SEEDS[@]}"; do
  seed="${SEEDS[$i]}"
  gpu="${GPUS[$i]}"
  log="${LOG_DIR}/webvision_seed${seed}.log"
  echo "[launch] seed=$seed on GPU $gpu  → $log"

  CUDA_VISIBLE_DEVICES="$gpu" \
    python TNDC_mod_labels_mllm.py \
      --dataset_name webvision_mini \
      --noise_mode real \
      --noise_ratio 0.0 \
      --image_dir "$WEBVISION_ROOT" \
      --webvision_num_class 50 \
      --seed "$seed" \
      --tag "$TAG" \
      --mllm_path "$MLLM_PATH" \
      > "$log" 2>&1 &

  pids+=($!)
done

echo "[wait] launched ${#pids[@]} jobs, pids=${pids[*]}"
echo "[wait] tail any log to monitor, e.g.:"
echo "       tail -f ${LOG_DIR}/webvision_seed42.log"

# Wait for all and surface any failure
fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    echo "[error] job pid=$pid failed"
    fail=1
  fi
done

if [ "$fail" -eq 0 ]; then
  echo "[done] all 5 seeds finished successfully."
  echo "[done] outputs in ./tndc_outputs/dino_mod_labels_webvision_mini_real_0.0_seed*_${TAG}.json"
else
  echo "[done] some jobs failed; check logs in ${LOG_DIR}/"
  exit 1
fi