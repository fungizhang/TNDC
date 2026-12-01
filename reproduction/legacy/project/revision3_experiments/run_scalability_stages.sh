#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-/home/zfj/env/dld/bin/python}
PROJECT=${PROJECT:-/mnt/zfj/NewEra/Projects/TNDC-main}
RESULTS=${RESULTS:-/mnt/zfj/NewEra/ExpResults/TNDC_R3/scalability}
MODEL=${MODEL:-/home/zfj/models/Qwen2.5-VL-7B-Instruct}
BUNDLE=${BUNDLE:-$RESULTS/clothing1m_noisy_full_dinov2.pth}

mkdir -p "$RESULTS/outputs" "$RESULTS/logs"
cd "$PROJECT"

for size in 64000 128000 256000 512000 1000000; do
  "$PYTHON" revision3_experiments/run_clothing1m_scalability.py \
    --dataset_name clothing1m \
    --noise_mode real \
    --noise_ratio 0.0 \
    --seed 42 \
    --full-feature-bundle "$BUNDLE" \
    --scale-size "$size" \
    --mllm_path "$MODEL" \
    --save_dir "$RESULTS/outputs" \
    --tag "scale_${size}" \
    2>&1 | tee "$RESULTS/logs/scale_${size}.log"
done
