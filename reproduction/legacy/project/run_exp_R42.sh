#!/usr/bin/env bash
# ===========================================================================
# Reviewer #4 Comment 2 (R4.2) — Sensitivity analysis for N and τ
# ===========================================================================
# Setup: CIFAR-100, IDN noise ratio 0.6.
#
# Two sweeps:
#   R4.2a (N):  τ = 0.4 (default), sweep N ∈ {1, 3, 5, 7, 10}
#   R4.2b (τ):  N = 5 (default),   sweep τ ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8}
#
# The default configuration (τ=0.4, N=5) is shared between both sweeps and
# only run once. The script skips configurations whose output JSON already
# exists, so it is safe to re-run after a partial completion.
#
# Total configurations: 5 + 7 - 1 = 11.
# Wall-clock estimate: ~3 hours on a single RTX 3090.
#
# Usage:
#   GPU=2 bash run_exp_R42.sh            # run on GPU 2
#   bash run_exp_R42.sh                  # default GPU 0
# ===========================================================================

set -euo pipefail

# -- config ----------------------------------------------------------------
DATASET="cifar100"
NOISE_MODE="idn"
NOISE_RATIO=0.6
SEED=42

GPU=${GPU:-0}
MLLM_PATH="/mnt/zfj/dataset/models/Qwen2.5-VL-7B-Instruct"
IMAGE_DIR="/mnt/zfj/dataset/cifar100_images/train"

OUT_DIR="./tndc_outputs"
LOG_DIR="logs/R42"
RESULTS_DIR="./results"

# Sweep specifications
N_VALUES=(1 3 5 7 10)
TAU_VALUES=(0.2 0.3 0.4 0.5 0.6 0.7 0.8)
DEFAULT_N=5
DEFAULT_TAU=0.4

# --------------------------------------------------------------------------
mkdir -p "$OUT_DIR" "$LOG_DIR" "$RESULTS_DIR"

echo "============================================================"
echo " Reviewer #4.2 sensitivity sweep"
echo "   Dataset:     ${DATASET}"
echo "   Noise:       ${NOISE_MODE}-${NOISE_RATIO}"
echo "   Seed:        ${SEED}"
echo "   GPU:         ${GPU}"
echo "   MLLM:        ${MLLM_PATH##*/}"
echo "============================================================"
echo ""

run_one() {
    local n=$1
    local tau=$2
    local tag=$3
    local out_json="${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${tag}.json"
    local log="${LOG_DIR}/${tag}.log"

    echo "----------------------------------------------------------"
    echo " [run] N=${n}  τ=${tau}  tag=${tag}"
    echo "----------------------------------------------------------"

    if [ -f "$out_json" ]; then
        echo "  Output already exists — skipping. ($out_json)"
        return
    fi

    CUDA_VISIBLE_DEVICES="$GPU" python TNDC_mod_labels_mllm.py \
        --dataset_name "$DATASET" \
        --noise_mode "$NOISE_MODE" \
        --noise_ratio "$NOISE_RATIO" \
        --seed "$SEED" \
        --image_dir "$IMAGE_DIR" \
        --mllm_path "$MLLM_PATH" \
        --save_dir "$OUT_DIR" \
        --N "$n" \
        --threshold "$tau" \
        --tag "$tag" \
        2>&1 | tee "$log"

    if [ ! -f "$out_json" ]; then
        echo "[!!] Run did not produce $out_json. See $log."
        exit 1
    fi
    echo "  -> $out_json"
}

# -- Default (shared by R4.2a and R4.2b) -----------------------------------
TAG_DEFAULT="R42_default_N${DEFAULT_N}_tau${DEFAULT_TAU}"
run_one "$DEFAULT_N" "$DEFAULT_TAU" "$TAG_DEFAULT"

# -- R4.2a: vary N at τ = default ------------------------------------------
echo ""
echo "############################################################"
echo " R4.2a — Sensitivity to N (τ = ${DEFAULT_TAU})"
echo "############################################################"
for n in "${N_VALUES[@]}"; do
    if [ "$n" = "$DEFAULT_N" ]; then
        echo "  [skip] N=${n} is the default (already run as ${TAG_DEFAULT})"
        continue
    fi
    run_one "$n" "$DEFAULT_TAU" "R42a_N${n}"
done

# -- R4.2b: vary τ at N = default ------------------------------------------
echo ""
echo "############################################################"
echo " R4.2b — Sensitivity to τ (N = ${DEFAULT_N})"
echo "############################################################"
for tau in "${TAU_VALUES[@]}"; do
    if [ "$tau" = "$DEFAULT_TAU" ]; then
        echo "  [skip] τ=${tau} is the default (already run as ${TAG_DEFAULT})"
        continue
    fi
    run_one "$DEFAULT_N" "$tau" "R42b_tau${tau}"
done

echo ""
echo "============================================================"
echo " DONE."
echo " All 11 configurations are in ${OUT_DIR}/"
echo " Next: run aggregate_R42.py to produce the summary tables and plots."
echo "============================================================"
