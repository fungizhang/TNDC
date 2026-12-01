#!/usr/bin/env bash
# ===========================================================================
# Reviewer #1 Comment 4 (R1.4) — Multi-seed runs for statistical analysis
# ===========================================================================
# Runs both TNDC (full pipeline) and the prototype-only baseline (no MLLM,
# no clustering) on five seeds for each of four datasets, enabling a
# paired Wilcoxon signed-rank test on (TNDC, baseline) pairs at the seed
# level.
#
# Each configuration's output JSON is checked first; existing files are
# skipped, so the script is safe to re-run and incrementally completes.
#
# Datasets:
#   CIFAR-10  IDN-0.6
#   CIFAR-100 IDN-0.6
#   Clothing1M (64K class-balanced subset)
#   mini-WebVision  (TNDC already has 5 seeds; only baseline runs are new)
#
# Total configurations: 40 (5 seeds × 2 settings × 4 datasets)
# Wall-clock estimate: ~2.5 hours on a single RTX 3090.
#
# Usage:
#   GPU=2 bash run_exp_R14.sh
# ===========================================================================

set -euo pipefail

GPU=${GPU:-0}
MLLM_PATH="/mnt/zfj/dataset/models/Qwen2.5-VL-7B-Instruct"
OUT_DIR="./tndc_outputs"
LOG_DIR="logs/R14"
SEEDS=(7 42 123 999 2024)

mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "============================================================"
echo " R1.4 multi-seed sweep"
echo "   GPU: $GPU"
echo "   seeds: ${SEEDS[*]}"
echo "============================================================"

# -- helper -----------------------------------------------------------------
run_one() {
    local dataset=$1
    local mode=$2
    local ratio=$3
    local image_dir=$4
    local seed=$5
    local extra_args=$6   # extra args (e.g. "--no_mllm --no_clustering")
    local tag=$7

    local out_json="${OUT_DIR}/dino_mod_labels_${dataset}_${mode}_${ratio}_seed${seed}_${tag}.json"
    local log="${LOG_DIR}/${dataset}_${mode}${ratio}_seed${seed}_${tag}.log"

    if [ -f "$out_json" ]; then
        echo "  [skip] $out_json exists"
        return 0
    fi

    echo "  [run]  $tag  $dataset $mode-$ratio  seed=$seed"

    # Some datasets don't take image_dir (clothing1m gets paths from .pth)
    local img_arg=""
    if [ -n "$image_dir" ]; then
        img_arg="--image_dir $image_dir"
    fi

    CUDA_VISIBLE_DEVICES="$GPU" python TNDC_mod_labels_mllm.py \
        --dataset_name "$dataset" \
        --noise_mode "$mode" \
        --noise_ratio "$ratio" \
        --seed "$seed" \
        $img_arg \
        --mllm_path "$MLLM_PATH" \
        --save_dir "$OUT_DIR" \
        $extra_args \
        --tag "$tag" \
        > "$log" 2>&1

    if [ ! -f "$out_json" ]; then
        echo "  [!!]   run did not produce $out_json. See $log."
        return 1
    fi
}

# -- sweep ------------------------------------------------------------------

echo ""
echo "##########  CIFAR-10  IDN-0.6  ##########"
for seed in "${SEEDS[@]}"; do
    # TNDC
    run_one cifar10 idn 0.6 "/mnt/zfj/dataset/cifar10_images/train" "$seed" "" "R14_c10_tndc"
    # baseline (prototype-only, no MLLM, no clustering)
    run_one cifar10 idn 0.6 "/mnt/zfj/dataset/cifar10_images/train" "$seed" \
        "--no_mllm --no_clustering" "R14_c10_baseline"
done

echo ""
echo "##########  CIFAR-100 IDN-0.6  ##########"
for seed in "${SEEDS[@]}"; do
    run_one cifar100 idn 0.6 "/mnt/zfj/dataset/cifar100_images/train" "$seed" "" "R14_c100_tndc"
    run_one cifar100 idn 0.6 "/mnt/zfj/dataset/cifar100_images/train" "$seed" \
        "--no_mllm --no_clustering" "R14_c100_baseline"
done

echo ""
echo "##########  Clothing1M (64K subset)  ##########"
for seed in "${SEEDS[@]}"; do
    # Note: clothing1m loads image paths from the precomputed .pth feature
    # file (extract_clothing1m_features.py), so image_dir is unused.
    run_one clothing1m real 0.0 "" "$seed" "" "R14_clothing1m_tndc"
    run_one clothing1m real 0.0 "" "$seed" \
        "--no_mllm --no_clustering" "R14_clothing1m_baseline"
done

echo ""
echo "##########  mini-WebVision  ##########"
# Note: TNDC main runs already exist as stats_webvision_mini_real_0.0_seed*_main.json
# We add only the baseline runs here.
for seed in "${SEEDS[@]}"; do
    run_one webvision_mini real 0.0 "/mnt/zfj/dataset/others" "$seed" "" "R14_webvision_tndc"
    run_one webvision_mini real 0.0 "/mnt/zfj/dataset/others" "$seed" \
        "--no_mllm --no_clustering" "R14_webvision_baseline"
done

echo ""
echo "============================================================"
echo " DONE."
echo "============================================================"
