#!/usr/bin/env bash
set -euo pipefail

PYTHON=/home/zfj/env/dld/bin/python
PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main
ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_R3/scalability_staged_prefixes
BUNDLE=/mnt/zfj/NewEra/ExpResults/TNDC_R3/scalability/clothing1m_noisy_full_dinov2.pth
MODEL=/home/zfj/models/Qwen2.5-VL-7B-Instruct
CLUSTER_PARENT_PID=${CLUSTER_PARENT_PID:-2670693}

mkdir -p "$ROOT/logs" "$ROOT/outputs" "$ROOT/checkpoints" "$ROOT/offload"

while kill -0 "$CLUSTER_PARENT_PID" 2>/dev/null; do
  sleep 60
done

if ! grep -q 'END_512000' "$ROOT/logs/cluster_all.log"; then
  echo "Cluster sequence did not finish successfully; arbitration was not started."
  exit 1
fi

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
for size in 64000 128000 256000 512000; do
  stats_file="$ROOT/outputs/stats_clothing1m_real_0.0_seed42_staged_${size}.json"
  if [[ -s "$stats_file" ]]; then
    echo "SKIP_COMPLETED_${size} stats=${stats_file}"
    continue
  fi
  gpu_group=$(wait_for_eight_gpus)
  echo "START_ARBITRATE_${size} GPUS=${gpu_group}"
  date -Is
  CUDA_VISIBLE_DEVICES="$gpu_group" "$PYTHON" \
    revision3_experiments/run_clothing1m_scalability_pipelined.py \
    --dataset_name clothing1m \
    --noise_mode real \
    --noise_ratio 0.0 \
    --seed 42 \
    --full-feature-bundle "$BUNDLE" \
    --scale-size "$size" \
    --mllm_path "$MODEL" \
    --mllm-gpu-max-gib 3 \
    --mllm-num-gpus 8 \
    --mllm-cpu-max-gib 240 \
    --mllm-offload-dir "$ROOT/offload/$size" \
    --save_dir "$ROOT/outputs" \
    --tag "staged_${size}" \
    --checkpoint-path "$ROOT/checkpoints/clothing1m_${size}_seed42.pth" \
    --stage arbitrate \
    2>&1 | tee "$ROOT/logs/arbitrate_${size}.log"
  echo "END_ARBITRATE_${size} GPUS=${gpu_group}"
  date -Is
done
