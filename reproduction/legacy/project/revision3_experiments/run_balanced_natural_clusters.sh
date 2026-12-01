#!/usr/bin/env bash
set -euo pipefail

PYTHON=/home/zfj/env/dld/bin/python
PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main
ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_balanced
MODEL=/home/zfj/models/Qwen2.5-VL-7B-Instruct

mkdir -p "$ROOT/checkpoints" "$ROOT/outputs" "$ROOT/logs"
cd "$PROJECT"

for seed in 42 43 44 45 46; do
  bundle="$ROOT/clothing1m_natural_balanced_497x14_seed${seed}.pth"
  checkpoint="$ROOT/checkpoints/balanced_seed${seed}.pth"
  echo "START_CLUSTER_SEED_${seed}"
  date -Is
  "$PYTHON" revision3_experiments/run_clothing1m_scalability_pipelined.py \
    --dataset_name clothing1m \
    --noise_mode real \
    --noise_ratio 0.0 \
    --seed "$seed" \
    --full-feature-bundle "$bundle" \
    --scale-size 6958 \
    --mllm_path "$MODEL" \
    --save_dir "$ROOT/outputs" \
    --tag "balanced_seed${seed}" \
    --checkpoint-path "$checkpoint" \
    --stage cluster
  echo "END_CLUSTER_SEED_${seed}"
  date -Is
done
