#!/usr/bin/env bash
set -euo pipefail

PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main/revision3_experiments
SCALE_ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_R3/scalability_staged_prefixes
BALANCED_ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_balanced

active_pid=$(pgrep -f 'run_clothing1m_scalability_pipelined.py.*--stage arbitrate' | head -n 1 || true)

for script in \
  run_staged_prefix_arbitration_when_gpu_free.sh \
  run_balanced_natural_arbitration_when_gpu_free.sh; do
  while read -r pid; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done < <(pgrep -f "^bash $PROJECT/$script$" || true)
done
sleep 2

if [[ -n "$active_pid" ]] && kill -0 "$active_pid" 2>/dev/null; then
  echo "Waiting for active arbitration PID $active_pid to finish before switching queues."
  while kill -0 "$active_pid" 2>/dev/null; do
    sleep 30
  done
fi

mkdir -p "$SCALE_ROOT/logs" "$BALANCED_ROOT/logs"
nohup "$PROJECT/run_staged_prefix_arbitration_when_gpu_free.sh" \
  > "$SCALE_ROOT/logs/gpu_watcher_multigpu.log" 2>&1 </dev/null &
scale_pid=$!

nohup env PRIOR_WATCHER_PID="$scale_pid" \
  "$PROJECT/run_balanced_natural_arbitration_when_gpu_free.sh" \
  > "$BALANCED_ROOT/logs/gpu_watcher_multigpu.log" 2>&1 </dev/null &
balanced_pid=$!

printf 'scalability_pid=%s\nbalanced_pid=%s\n' "$scale_pid" "$balanced_pid" | \
  tee "$BALANCED_ROOT/multigpu_queue_pids.txt"
