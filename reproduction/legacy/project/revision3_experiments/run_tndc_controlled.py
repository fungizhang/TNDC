#!/usr/bin/env python3
"""Run the existing TNDC implementation on a clean real-image IDN bundle."""

from __future__ import annotations

import json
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
    parser.add_argument("--controlled-feature-bundle", type=Path, required=True)
    parser.add_argument("--controlled-noise-labels", type=Path, required=True)
    args = parser.parse_args()
    core.set_seed(args.seed)
    core.COUNT = core.Counters()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    start = time.time()

    bundle = torch.load(args.controlled_feature_bundle, map_location="cpu")
    features = bundle["features"].to(device)
    clean_labels = bundle["clean_labels"].to(device).long()
    image_paths = list(bundle["image_paths"])
    class_names = list(bundle["class_names"])
    noise_values = json.loads(args.controlled_noise_labels.read_text(encoding="utf-8"))
    noise_labels = torch.tensor(noise_values, dtype=torch.long, device=device)
    if not (len(features) == len(clean_labels) == len(noise_labels) == len(image_paths)):
        raise RuntimeError("Controlled feature/image/clean/noisy lengths do not match")
    num_classes = len(class_names)
    if int(clean_labels.max()) >= num_classes or int(noise_labels.max()) >= num_classes:
        raise ValueError("A label is outside the class-name range")

    print(
        f"[controlled] samples={len(features)}, classes={num_classes}, "
        f"noise_rate={(noise_labels != clean_labels).float().mean().item():.6f}"
    )
    ndc_stats = core.analyze_noise_class_accuracy(clean_labels, noise_labels, num_classes)
    arbiter = None
    if not args.no_mllm:
        arbiter = core.MLLMArbiter(
            args.mllm_path,
            max_new_tokens=args.mllm_max_new_tokens,
            prompt_template=args.prompt_template,
        )
    cluster_stats, _, rep_per_class = core.hdbscan_cluster_analysis(
        features, noise_labels, clean_labels, class_names, image_paths,
        arbiter, args, rng,
    )
    results, new_labels, open_set_mask = core.reassign_labels_by_centroid(
        features, noise_labels, clean_labels, rep_per_class, args, device,
    )
    core.COUNT.total_time = time.time() - start
    # The original stats serializer stores vars(args) directly and therefore
    # expects JSON-native values rather than pathlib.Path objects.
    args.controlled_feature_bundle = str(args.controlled_feature_bundle)
    args.controlled_noise_labels = str(args.controlled_noise_labels)
    core.save_outputs(
        args, new_labels, open_set_mask, results, cluster_stats, ndc_stats
    )


if __name__ == "__main__":
    main()
