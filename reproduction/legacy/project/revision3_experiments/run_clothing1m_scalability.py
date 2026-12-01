#!/usr/bin/env python3
"""Benchmark TNDC preprocessing on nested Clothing1M scale prefixes."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import TNDC_mod_labels_mllm as core


def main() -> None:
    parser = core.build_parser()
    parser.add_argument("--full-feature-bundle", type=Path, required=True)
    parser.add_argument("--scale-size", type=int, required=True)
    args = parser.parse_args()
    core.set_seed(args.seed)
    core.COUNT = core.Counters()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    started = time.time()

    bundle = torch.load(args.full_feature_bundle, map_location="cpu")
    available = len(bundle["features"])
    sample_count = min(args.scale_size, available)
    features = bundle["features"][:sample_count].contiguous()
    noisy_labels = bundle["noisy_labels"][:sample_count].long()
    image_paths = list(bundle["image_paths"][:sample_count])
    class_names = list(bundle["class_names"])
    num_classes = len(class_names)
    checkpoint_times = bundle.get("meta", {}).get("timing_checkpoints_seconds", {})
    feature_seconds = checkpoint_times.get(sample_count, checkpoint_times.get(str(sample_count)))
    args.feature_extraction_seconds = feature_seconds
    args.actual_scale_size = sample_count
    print(
        f"[scale] requested={args.scale_size}, actual={sample_count}, "
        f"feature_seconds={feature_seconds}"
    )

    ndc_stats = core.analyze_noise_class_accuracy(None, noisy_labels, num_classes)
    arbiter = None
    if not args.no_mllm:
        arbiter = core.MLLMArbiter(
            args.mllm_path,
            max_new_tokens=args.mllm_max_new_tokens,
            prompt_template=args.prompt_template,
        )
    cluster_stats, _, representatives = core.hdbscan_cluster_analysis(
        features, noisy_labels, None, class_names, image_paths,
        arbiter, args, rng,
    )
    results, new_labels, open_set_mask = core.reassign_labels_by_centroid(
        features, noisy_labels, None, representatives, args, device,
    )
    core.COUNT.total_time = time.time() - started
    args.full_feature_bundle = str(args.full_feature_bundle)
    core.save_outputs(
        args, new_labels, open_set_mask, results, cluster_stats, ndc_stats
    )


if __name__ == "__main__":
    main()
