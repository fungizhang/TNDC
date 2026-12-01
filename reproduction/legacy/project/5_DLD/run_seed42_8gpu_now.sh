#!/usr/bin/env bash
set -u

PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main
PYTHON=/home/zfj/env/dld/bin/python
ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_Table2_DLD
LOGDIR="$ROOT/logs"
STATUS="$ROOT/seed42_8gpu_status.tsv"
GPU_LIST=(0 1 2 3 4 5 6 7)
MIN_FREE_MIB=2048

mkdir -p "$LOGDIR" "$ROOT/seed42/webvision/cache" "$ROOT/seed42/webvision/output" \
  "$ROOT/seed42/clothing1m/cache" "$ROOT/seed42/clothing1m/output"

exec 9>"$ROOT/seed42_8gpu.lock"
if ! flock -n 9; then
  echo "The seed42 eight-GPU run is already active." >&2
  exit 2
fi

echo -e "time\tevent\tdetail" > "$STATUS"

minimum_free_memory() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
    awk 'NR==1{m=$1+0} {if (($1+0)<m) m=$1+0} END{print m}'
}

run_guarded() {
  local name=$1
  local console_log=$2
  shift 2
  echo -e "$(date -Is)\tlaunching\t$name on GPUs 0-7" >> "$STATUS"

  setsid ionice -c2 -n7 nice -n 10 env \
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$@" > "$console_log" 2>&1 &
  local pid=$!
  echo -e "$(date -Is)\tstarted\t$name PID $pid" >> "$STATUS"

  while kill -0 "$pid" 2>/dev/null; do
    local free_mib
    free_mib=$(minimum_free_memory)
    echo -e "$(date -Is)\tmemory\t$name minimum free ${free_mib} MiB" >> "$STATUS"
    if (( free_mib < MIN_FREE_MIB )); then
      echo -e "$(date -Is)\tguard_stop\t$name stopped because minimum free memory fell below ${MIN_FREE_MIB} MiB" >> "$STATUS"
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      return 90
    fi
    sleep 30
  done

  wait "$pid"
  local rc=$?
  echo -e "$(date -Is)\tfinished\t$name exit $rc" >> "$STATUS"
  return "$rc"
}

cd "$PROJECT/5_DLD" || exit 3

run_guarded webvision "$LOGDIR/webvision_seed42_console.log" \
  "$PYTHON" train_dld_tndc_webvision.py \
    --gpu_devices "${GPU_LIST[@]}" --seed 42 --nepoch 300 --batch_size 128 --grad_accum_steps 2 --num_workers 4 \
    --data_root /mnt/zfj/dataset/others \
    --label_path "$PROJECT/tndc_outputs/dino_mod_labels_webvision_mini_real_0.0_seed42_main.json" \
    --open_set_mask "$PROJECT/tndc_outputs/open_set_mask_webvision_mini_real_0.0_seed42_main.json" \
    --cache_dir "$ROOT/seed42/webvision/cache" \
    --output_dir "$ROOT/seed42/webvision/output" \
    --log_name "$LOGDIR/webvision_seed42_metrics.log"
rc_web=$?
if (( rc_web != 0 )); then
  echo -e "$(date -Is)\tfailed\tWebVision failed or was guard-stopped; Clothing1M not launched" >> "$STATUS"
  exit "$rc_web"
fi

run_guarded clothing1m "$LOGDIR/clothing1m_seed42_console.log" \
  "$PYTHON" train_dld_tndc_clothing1m.py \
    --gpu_devices "${GPU_LIST[@]}" --seed 42 --nepoch 300 --batch_size 128 --grad_accum_steps 2 --num_workers 4 \
    --data_root /mnt/zfj/dataset/clothing1M \
    --feature_bundle "$PROJECT/saved_features/clothing1m_features_no_aug.pth" \
    --label_path "$PROJECT/tndc_outputs/dino_mod_labels_clothing1m_real_0.0_seed42_main_64k_seed42.json" \
    --open_set_mask "$PROJECT/tndc_outputs/open_set_mask_clothing1m_real_0.0_seed42_main_64k_seed42.json" \
    --cache_dir "$ROOT/seed42/clothing1m/cache" \
    --output_dir "$ROOT/seed42/clothing1m/output" \
    --cc_model_path /home/zfj/projects/LRA-diffusion-main/model/CC_net.pt \
    --log_name "$LOGDIR/clothing1m_seed42_metrics.log"
rc_cloth=$?

if (( rc_cloth == 0 )); then
  echo -e "$(date -Is)\tcomplete\tboth jobs succeeded" >> "$STATUS"
  exit 0
fi
echo -e "$(date -Is)\tfailed\tClothing1M failed or was guard-stopped" >> "$STATUS"
exit "$rc_cloth"
