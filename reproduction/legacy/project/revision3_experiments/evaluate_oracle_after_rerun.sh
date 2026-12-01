#!/usr/bin/env bash
set -euo pipefail

WAIT_PID=${1:?Usage: evaluate_oracle_after_rerun.sh PID}
PYTHON=/home/zfj/env/dld/bin/python
PROJECT=/mnt/zfj/NewEra/Projects/TNDC-main
ROOT=/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_oracle_selected

while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 30
done

corrected="$ROOT/outputs/dino_mod_labels_clothing1m_real_0.0_seed42_oracle_rerun.json"
if [[ ! -s "$corrected" ]]; then
  echo "Oracle rerun exited without corrected-label output." >&2
  exit 1
fi

"$PYTHON" "$PROJECT/revision3_experiments/evaluate_balanced_natural_tndc.py" \
  --bundle "$ROOT/clothing1m_oracle_gain_497x14.pth" \
  --corrected-labels "$corrected" \
  --output "$ROOT/rerun_evaluation.json" \
  > "$ROOT/logs/rerun_evaluation.log" 2>&1

echo "ORACLE_RERUN_EVALUATION_COMPLETE"
