#!/usr/bin/env bash
set -euo pipefail

PYTHON=/home/zfj/env/dld/bin/python
PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main
ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_balanced
MODEL=/home/zfj/models/Qwen2.5-VL-7B-Instruct
PRIOR_WATCHER_PID=${PRIOR_WATCHER_PID:-3946634}

mkdir -p "$ROOT/checkpoints" "$ROOT/outputs" "$ROOT/logs" "$ROOT/offload" "$ROOT/evaluation"

# Preserve the already queued scalability experiment and start this experiment after it.
while kill -0 "$PRIOR_WATCHER_PID" 2>/dev/null; do
  sleep 60
done

wait_for_eight_gpus() {
  local index free selected=()
  while true; do
    selected=()
    while IFS=',' read -r index free; do
      index=${index//[[:space:]]/}
      free=${free//[[:space:]]/}
      if (( free >= 6000 )); then
        selected+=("$index")
        if (( ${#selected[@]} == 8 )); then
          local joined
          joined=$(IFS=,; echo "${selected[*]}")
          echo "$joined"
          return 0
        fi
      fi
    done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
    sleep 60
  done
}

cd "$PROJECT"
for seed in 42 43 44 45 46; do
  gpu_group=$(wait_for_eight_gpus)
  bundle="$ROOT/clothing1m_natural_balanced_497x14_seed${seed}.pth"
  checkpoint="$ROOT/checkpoints/balanced_seed${seed}.pth"
  echo "START_ARBITRATE_SEED_${seed} GPUS=${gpu_group}"
  date -Is
  CUDA_VISIBLE_DEVICES="$gpu_group" "$PYTHON" \
    revision3_experiments/run_clothing1m_scalability_pipelined.py \
    --dataset_name clothing1m \
    --noise_mode real \
    --noise_ratio 0.0 \
    --seed "$seed" \
    --full-feature-bundle "$bundle" \
    --scale-size 6958 \
    --mllm_path "$MODEL" \
    --mllm-gpu-max-gib 3 \
    --mllm-num-gpus 8 \
    --mllm-cpu-max-gib 240 \
    --mllm-offload-dir "$ROOT/offload/seed${seed}" \
    --save_dir "$ROOT/outputs" \
    --tag "balanced_seed${seed}" \
    --checkpoint-path "$checkpoint" \
    --stage arbitrate \
    2>&1 | tee "$ROOT/logs/arbitrate_seed${seed}.log"

  "$PYTHON" revision3_experiments/evaluate_balanced_natural_tndc.py \
    --bundle "$bundle" \
    --corrected-labels "$ROOT/outputs/dino_mod_labels_clothing1m_real_0.0_seed${seed}_balanced_seed${seed}.json" \
    --output "$ROOT/evaluation/balanced_seed${seed}.json" \
    > "$ROOT/logs/evaluate_seed${seed}.log" 2>&1
  echo "END_ARBITRATE_SEED_${seed} GPUS=${gpu_group}"
  date -Is
done

"$PYTHON" revision3_experiments/summarize_balanced_natural_tndc.py \
  --input-dir "$ROOT/evaluation" \
  --output "$ROOT/evaluation/summary_5seeds.json" \
  > "$ROOT/logs/evaluation_summary.log" 2>&1
echo "ALL_BALANCED_NATURAL_RUNS_COMPLETE"
