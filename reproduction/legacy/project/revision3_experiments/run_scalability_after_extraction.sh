#!/usr/bin/env bash
set -euo pipefail

EXTRACT_PID=${1:?usage: run_scalability_after_extraction.sh EXTRACT_PID}
PROJECT=${PROJECT:-/mnt/zfj/NewEra/Projects/TNDC-main}
RESULTS=${RESULTS:-/mnt/zfj/NewEra/ExpResults/TNDC_R3/scalability}
BUNDLE=${BUNDLE:-$RESULTS/clothing1m_noisy_full_dinov2.pth}

echo "Waiting for feature-extraction PID ${EXTRACT_PID} ..."
while kill -0 "$EXTRACT_PID" 2>/dev/null; do
  sleep 30
done

if [[ ! -s "$BUNDLE" ]]; then
  echo "Feature bundle was not created: $BUNDLE" >&2
  exit 1
fi

echo "Feature extraction complete; starting nested scalability stages."
cd "$PROJECT/revision3_experiments"
exec bash run_scalability_stages.sh
