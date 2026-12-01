#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 GPU_ID WAIT_PID REGIME(ndc|non_ndc)" >&2
  exit 2
fi

GPU_ID="$1"
WAIT_PID="$2"
REGIME="$3"
if [[ "$REGIME" != "ndc" && "$REGIME" != "non_ndc" ]]; then
  echo "REGIME must be ndc or non_ndc" >&2
  exit 2
fi

while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 30
done

PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main
RESULTS=/mnt/zfj/NewEra/ExpResults/TNDC_R3
PYTHON=/home/zfj/env/dld/bin/python
MODEL=/home/zfj/models/Qwen2.5-VL-7B-Instruct
RUNNER="$PROJECT/revision3_experiments/run_tndc_controlled_pipelined.py"
OFFLOAD="/tmp/tndc_mllm_offload_gpu${GPU_ID}"

mkdir -p "$RESULTS/logs" "$RESULTS/controlled_tndc/clothing1m_pairs" \
  "$RESULTS/controlled_tndc/webvision_idn60"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$RUNNER" \
  --dataset_name clothing1m --noise_mode idn --noise_ratio 0.6 \
  --controlled-feature-bundle "$RESULTS/natural_ndc_clean_train/clothing1m_natural_pairs_dinov2_protocol.pth" \
  --controlled-noise-labels "$RESULTS/controlled_idn/clothing1m_pairs/clothing1m_natural_clean_noisy_pairs_idn_0.6_${REGIME}_seed42.json" \
  --mllm_path "$MODEL" --mllm-gpu-max-gib 22 --mllm-cpu-max-gib 240 \
  --mllm-offload-dir "$OFFLOAD" \
  --save_dir "$RESULTS/controlled_tndc/clothing1m_pairs" \
  --tag "pairs_idn60_${REGIME}" \
  > "$RESULTS/logs/clothing_pairs_idn60_${REGIME}.log" 2>&1

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON" "$RUNNER" \
  --dataset_name webvision_mini --noise_mode idn --noise_ratio 0.6 \
  --controlled-feature-bundle "$RESULTS/features/webvision_clean_val50_dinov2.pth" \
  --controlled-noise-labels "$RESULTS/controlled_idn/webvision/webvision_clean_val_50_idn_0.6_${REGIME}_seed42.json" \
  --mllm_path "$MODEL" --mllm-gpu-max-gib 22 --mllm-cpu-max-gib 240 \
  --mllm-offload-dir "$OFFLOAD" \
  --save_dir "$RESULTS/controlled_tndc/webvision_idn60" \
  --tag "idn60_${REGIME}" \
  > "$RESULTS/logs/webvision_idn60_${REGIME}.log" 2>&1

echo "Completed Clothing1M-60 and WebVision-60 for ${REGIME}."
