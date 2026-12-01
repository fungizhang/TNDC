#!/usr/bin/env python3
"""Benchmark class-pipelined TNDC on nested Clothing1M prefixes."""

from __future__ import annotations

import sys
import time
from pathlib import Path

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
    parser.add_argument("--full-feature-bundle", type=Path, required=True)
    parser.add_argument("--scale-size", type=int, required=True)
    parser.add_argument("--mllm-gpu-max-gib", type=int, default=22)
    parser.add_argument(
        "--mllm-num-gpus",
        type=int,
        default=1,
        help="Number of CUDA-visible GPUs across which to shard the MLLM.",
    )
    parser.add_argument("--mllm-cpu-max-gib", type=int, default=240)
    parser.add_argument("--mllm-offload-dir", type=Path, default=Path("/tmp/tndc_mllm_offload"))
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help="Class-level checkpoint; completed classes are resumed automatically.",
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="Ignore an existing checkpoint."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "cluster", "arbitrate"),
        default="all",
        help=(
            "cluster: checkpoint CPU HDBSCAN and exit without loading the MLLM; "
            "arbitrate: reuse cluster caches and run MLLM/correction; all: both."
        ),
    )
    args = parser.parse_args()
    core.set_seed(args.seed)
    core.COUNT = core.Counters()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    started = time.time()

    bundle = torch.load(args.full_feature_bundle, map_location="cpu")
    sample_count = min(args.scale_size, len(bundle["features"]))
    features = bundle["features"][:sample_count].contiguous()
    noisy_labels = bundle["noisy_labels"][:sample_count].long()
    image_paths = list(bundle["image_paths"][:sample_count])
    class_names = list(bundle["class_names"])
    checkpoint_times = bundle.get("meta", {}).get("timing_checkpoints_seconds", {})
    feature_seconds = checkpoint_times.get(
        sample_count, checkpoint_times.get(str(sample_count))
    )
    ndc_stats = core.analyze_noise_class_accuracy(
        None, noisy_labels, len(class_names)
    )

    checkpoint_path = args.checkpoint_path
    if checkpoint_path is None:
        checkpoint_path = (
            Path(args.save_dir)
            / "checkpoints"
            / f"clothing1m_scale_{sample_count}_seed{args.seed}.pth"
        )
    precluster_timing = precompute_hdbscan_class_caches(
        core, features, noisy_labels, class_names, args, checkpoint_path
    )
    if args.stage == "cluster":
        print(
            f"[cluster stage complete] checkpoint={checkpoint_path}; "
            "MLLM was not loaded and no GPU stage was started."
        )
        return

    arbiter = MemoryCappedMLLMArbiter(
        core,
        args.mllm_path,
        max_new_tokens=args.mllm_max_new_tokens,
        prompt_template=args.prompt_template,
        gpu_max_gib=args.mllm_gpu_max_gib,
        num_gpus=args.mllm_num_gpus,
        cpu_max_gib=args.mllm_cpu_max_gib,
        offload_dir=args.mllm_offload_dir,
    )
    cluster_stats, _, representatives, pipeline_timing = (
        hdbscan_cluster_analysis_pipelined(
            core,
            features,
            noisy_labels,
            None,
            class_names,
            image_paths,
            arbiter,
            args,
            checkpoint_path=checkpoint_path,
            resume=not args.no_resume,
        )
    )
    release_arbiter(arbiter)
    del arbiter
    results, new_labels, open_set_mask = core.reassign_labels_by_centroid(
        features, noisy_labels, None, representatives, args, device
    )
    core.COUNT.total_time = time.time() - started

    args.pipeline_classes = True
    args.pipeline_wall_seconds = pipeline_timing["pipeline_wall_seconds"]
    args.pipeline_overlap_seconds = pipeline_timing["overlap_seconds"]
    args.delayed_mllm_load = True
    args.precluster_wall_seconds = precluster_timing["wall_seconds"]
    args.precluster_hdbscan_seconds = precluster_timing["hdbscan_seconds"]
    args.feature_extraction_seconds = feature_seconds
    args.actual_scale_size = sample_count
    args.full_feature_bundle = str(args.full_feature_bundle)
    args.mllm_offload_dir = str(args.mllm_offload_dir)
    args.checkpoint_path = str(checkpoint_path)
    core.save_outputs(
        args, new_labels, open_set_mask, results, cluster_stats, ndc_stats
    )


if __name__ == "__main__":
    main()
