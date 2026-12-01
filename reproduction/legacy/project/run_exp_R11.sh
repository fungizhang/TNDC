#!/usr/bin/env bash
# ========================================================================
# Reviewer #1 Comment 1 (R1.1) — Novelty isolation experiment
# ========================================================================
# Setup: CIFAR-100, IDN noise, ratio 0.6
# Compares 4 variants of TNDC's pipeline to show that the full method
# is genuinely co-designed (not a trivial integration of existing tools).
#
# Variants:
#   A. Clustering-only       (--no_mllm)
#   B. MLLM-only             (--no_clustering)
#   C. Naive baseline        (--no_clustering --no_mllm)
#   D. Full TNDC             (no flags)
#
# Total wall-clock: ~40 minutes on a single 3090
#
# Usage:
#   bash run_exp_R11.sh
# ========================================================================

set -euo pipefail

# -- config ------------------------------------------------------------
DATASET="cifar100"
NOISE_MODE="idn"
NOISE_RATIO=0.6
SEED=42

GPU=${GPU:-0}                         # set GPU=2 etc. to override
MLLM_PATH="/mnt/zfj/dataset/models/Qwen2.5-VL-7B-Instruct"
IMAGE_DIR="./datasets/${DATASET}_images/train"

NDC_FILE="results/ndc_classes_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}.json"
OUT_DIR="./tndc_outputs"
LOG_DIR="logs/R11"
RESULTS_DIR="results"
TAG_PREFIX="R11"
# ----------------------------------------------------------------------

mkdir -p "$OUT_DIR" "$LOG_DIR" "$RESULTS_DIR"

echo "============================================================"
echo " Reviewer #1.1 isolation experiment"
echo "   Dataset:     ${DATASET}"
echo "   Noise mode:  ${NOISE_MODE}"
echo "   Noise ratio: ${NOISE_RATIO}"
echo "   Seed:        ${SEED}"
echo "   GPU:         ${GPU}"
echo "============================================================"
echo ""

# ----------------------------------------------------------------------
# Step 0: Identify NDC classes (so we know which subset to evaluate on)
# ----------------------------------------------------------------------
echo "[step 0] Identifying NDC classes ..."
if [ ! -f "$NDC_FILE" ]; then
    python identify_ndc_classes.py \
        --dataset_name "$DATASET" \
        --noise_mode "$NOISE_MODE" \
        --noise_ratio "$NOISE_RATIO" \
        --seed "$SEED" \
        --output "$NDC_FILE" \
        2>&1 | tee "${LOG_DIR}/00_identify_ndc.log"
else
    echo "  NDC file already exists at $NDC_FILE — skipping."
fi

# Sanity check NDC file exists and has > 0 classes
n_ndc=$(python -c "import json; d=json.load(open('$NDC_FILE')); print(d['num_ndc_classes'])")
if [ "$n_ndc" -eq 0 ]; then
    echo "[!!] No NDC classes found at IDN $NOISE_RATIO."
    echo "     Try a higher noise ratio (e.g. 0.8) or a different noise mode."
    exit 1
fi
echo "  Found $n_ndc NDC classes."
echo ""

# ----------------------------------------------------------------------
# Step 1-4: Run 4 ablation variants
# ----------------------------------------------------------------------
COMMON_ARGS=(
    --dataset_name "$DATASET"
    --noise_mode "$NOISE_MODE"
    --noise_ratio "$NOISE_RATIO"
    --seed "$SEED"
    --image_dir "$IMAGE_DIR"
    --mllm_path "$MLLM_PATH"
    --save_dir "$OUT_DIR"
)

# Map of variants → flags + tag
declare -A VARIANT_FLAGS=(
    [A]="--no_mllm --fallback_mode centrality"
    [A_prime]="--no_mllm --fallback_mode largest"
    [B]="--no_clustering"
    [C]="--no_clustering --no_mllm"
    [D]=""
)
declare -A VARIANT_NAMES=(
    [A]="Clustering-only_centrality"
    [A_prime]="Clustering-only_largest"
    [B]="MLLM-only"
    [C]="Naive baseline"
    [D]="Full TNDC"
)

# Run variants in order C, A, A', B, D (cheapest to most expensive)
for V in C A A_prime B D; do
    TAG="${TAG_PREFIX}_${V}"
    NAME="${VARIANT_NAMES[$V]}"
    FLAGS="${VARIANT_FLAGS[$V]}"
    OUT_JSON="${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${TAG}.json"
    LOG="${LOG_DIR}/${V}_${NAME// /_}.log"

    echo "----------------------------------------------------------"
    echo "[step ${V}] ${NAME}   (flags: ${FLAGS:-<none>})"
    echo "----------------------------------------------------------"

    if [ -f "$OUT_JSON" ]; then
        echo "  Output already exists — skipping. ($OUT_JSON)"
        echo "  (Delete the file to force a re-run.)"
        continue
    fi

    CUDA_VISIBLE_DEVICES="$GPU" \
    python TNDC_mod_labels_mllm.py \
        "${COMMON_ARGS[@]}" \
        $FLAGS \
        --tag "$TAG" \
        2>&1 | tee "$LOG"

    if [ ! -f "$OUT_JSON" ]; then
        echo "[!!] Variant ${V} did not produce $OUT_JSON. Check $LOG."
        exit 1
    fi
    echo "  -> $OUT_JSON"
    echo ""
done

# ----------------------------------------------------------------------
# Step 5: Evaluate all 4 on the NDC subset
# ----------------------------------------------------------------------
echo "----------------------------------------------------------"
echo "[step 5] Evaluating on NDC subset"
echo "----------------------------------------------------------"

python evaluate_R11_isolation.py \
    --ndc_file "$NDC_FILE" \
    --variant_files \
        C:"${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${TAG_PREFIX}_C.json" \
        A:"${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${TAG_PREFIX}_A.json" \
        A_prime:"${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${TAG_PREFIX}_A_prime.json" \
        B:"${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${TAG_PREFIX}_B.json" \
        D:"${OUT_DIR}/dino_mod_labels_${DATASET}_${NOISE_MODE}_${NOISE_RATIO}_seed${SEED}_${TAG_PREFIX}_D.json" \
    --output_dir "$RESULTS_DIR" \
    --tag "$TAG_PREFIX"

echo ""
echo "============================================================"
echo " DONE."
echo " Final table:  ${RESULTS_DIR}/table_${TAG_PREFIX}.txt"
echo " CSV:          ${RESULTS_DIR}/table_${TAG_PREFIX}.csv"
echo "============================================================"
