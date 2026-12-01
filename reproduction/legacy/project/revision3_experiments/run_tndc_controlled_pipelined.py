#!/usr/bin/env python3
"""Run controlled TNDC with overlapped CPU clustering and GPU arbitration."""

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
from revision3_experiments.tndc_pipelined import (
    MemoryCappedMLLMArbiter,
    hdbscan_cluster_analysis_pipelined,
    precompute_hdbscan_class_caches,
    release_arbiter,
)


def main() -> None:
    parser = core.build_parser()
    parser.add_argument("--controlled-feature-bundle", type=Path, required=True)
    parser.add_argument("--controlled-noise-labels", type=Path, required=True)
    parser.add_argument("--mllm-gpu-max-gib", type=int, default=22)
    parser.add_argument("--mllm-cpu-max-gib", type=int, default=240)
    parser.add_argument("--mllm-offload-dir", type=Path, default=Path("/tmp/tndc_mllm_offload"))
    parser.add_argument("--checkpoint-path", type=Path)
    args = parser.parse_args()
    core.set_seed(args.seed)
    core.COUNT = core.Counters()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    started = time.time()

    bundle = torch.load(args.controlled_feature_bundle, map_location="cpu")
    features = bundle["features"]
    clean_labels = bundle["clean_labels"].long()
    image_paths = list(bundle["image_paths"])
    class_names = list(bundle["class_names"])
    noise_values = json.loads(args.controlled_noise_labels.read_text(encoding="utf-8"))
    noise_labels = torch.tensor(noise_values, dtype=torch.long)
    if not (len(features) == len(clean_labels) == len(noise_labels) == len(image_paths)):
        raise RuntimeError("Feature/image/clean/noisy lengths do not match")
    ndc_stats = core.analyze_noise_class_accuracy(
        clean_labels, noise_labels, len(class_names)
    )

    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = (
            Path(args.save_dir)
            / "checkpoints"
            / f"{args.dataset_name}_idn_{args.noise_ratio}_seed{args.seed}_{args.tag or 'full'}.pth"
        )
    precluster_timing = precompute_hdbscan_class_caches(
        core, features, noise_labels, class_names, args, checkpoint_path
    )

    arbiter = MemoryCappedMLLMArbiter(
        core,
        args.mllm_path,
        max_new_tokens=args.mllm_max_new_tokens,
        prompt_template=args.prompt_template,
        gpu_max_gib=args.mllm_gpu_max_gib,
        cpu_max_gib=args.mllm_cpu_max_gib,
        offload_dir=args.mllm_offload_dir,
    )
    cluster_stats, _, representatives, pipeline_timing = (
        hdbscan_cluster_analysis_pipelined(
            core,
            features,
            noise_labels,
            clean_labels,
            class_names,
            image_paths,
            arbiter,
            args,
            checkpoint_path=checkpoint_path,
        )
    )
    release_arbiter(arbiter)
    del arbiter
    results, new_labels, open_set_mask = core.reassign_labels_by_centroid(
        features, noise_labels, clean_labels, representatives, args, device
    )
    core.COUNT.total_time = time.time() - started
    args.pipeline_classes = True
    args.pipeline_wall_seconds = pipeline_timing["pipeline_wall_seconds"]
    args.pipeline_overlap_seconds = pipeline_timing["overlap_seconds"]
    args.delayed_mllm_load = True
    args.precluster_wall_seconds = precluster_timing["wall_seconds"]
    args.precluster_hdbscan_seconds = precluster_timing["hdbscan_seconds"]
    args.controlled_feature_bundle = str(args.controlled_feature_bundle)
    args.controlled_noise_labels = str(args.controlled_noise_labels)
    args.mllm_offload_dir = str(args.mllm_offload_dir)
    args.checkpoint_path = str(checkpoint_path)
    core.save_outputs(
        args, new_labels, open_set_mask, results, cluster_stats, ndc_stats
    )


if __name__ == "__main__":
    main()
