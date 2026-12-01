#!/usr/bin/env python3
"""CPU equivalence test for sequential and class-pipelined TNDC arbitration."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import TNDC_mod_labels_mllm as core
from revision3_experiments.tndc_pipelined import (
    hdbscan_cluster_analysis_pipelined,
    precompute_hdbscan_class_caches,
)


class DeterministicArbiter:
    def judge(self, image: Image.Image, class_name: str) -> bool:
        red = image.getpixel((0, 0))[0]
        return (red + len(class_name)) % 3 != 0


def normalize_stats(stats: dict) -> dict:
    return {int(label): dict(values) for label, values in stats.items()}


def main() -> None:
    rng = np.random.default_rng(7)
    labels = np.repeat(np.arange(3), 60)
    features = []
    for label in range(3):
        for index in range(60):
            subcluster = index % 3
            center = np.zeros(8, dtype=np.float32)
            center[label] = 6.0
            center[3 + subcluster] = 3.0
            features.append(center + rng.normal(0, 0.08, size=8))
    features_t = torch.tensor(np.asarray(features), dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    args = SimpleNamespace(
        seed=42,
        no_clustering=False,
        no_mllm=False,
        K=3,
        N=2,
        threshold=0.5,
        min_representative_samples=10,
        min_cluster_size=3,
        cluster_metric="euclidean",
        cluster_algo="hdbscan",
        dbscan_eps=0.5,
        dbscan_min_samples=None,
        ap_damping=0.9,
        fallback_mode="centrality",
        no_cluster_n_samples=None,
    )
    class_names = ["alpha", "beta", "gamma"]

    with tempfile.TemporaryDirectory(prefix="tndc_pipeline_test_") as tmp:
        image_paths = []
        for index in range(len(labels)):
            path = Path(tmp) / f"{index:04d}.png"
            Image.new("RGB", (2, 2), color=(index % 256, 0, 0)).save(path)
            image_paths.append(str(path))

        core.COUNT = core.Counters()
        seq_stats, seq_checked, seq_reps = core.hdbscan_cluster_analysis(
            features_t,
            labels_t,
            None,
            class_names,
            image_paths,
            DeterministicArbiter(),
            args,
            np.random.default_rng(args.seed),
        )
        core.COUNT = core.Counters()
        checkpoint_path = Path(tmp) / "pipeline_checkpoint.pth"
        pipe_stats, pipe_checked, pipe_reps, _ = hdbscan_cluster_analysis_pipelined(
            core,
            features_t,
            labels_t,
            None,
            class_names,
            image_paths,
            DeterministicArbiter(),
            args,
            checkpoint_path=checkpoint_path,
        )
        core.COUNT = core.Counters()
        resumed_stats, resumed_checked, resumed_reps, _ = (
            hdbscan_cluster_analysis_pipelined(
                core,
                features_t,
                labels_t,
                None,
                class_names,
                image_paths,
                DeterministicArbiter(),
                args,
                checkpoint_path=checkpoint_path,
            )
        )
        checkpoint_path.unlink()
        core.COUNT = core.Counters()
        cached_stats, cached_checked, cached_reps, _ = (
            hdbscan_cluster_analysis_pipelined(
                core,
                features_t,
                labels_t,
                None,
                class_names,
                image_paths,
                DeterministicArbiter(),
                args,
                checkpoint_path=checkpoint_path,
            )
        )
        staged_checkpoint = Path(tmp) / "staged_checkpoint.pth"
        precompute_hdbscan_class_caches(
            core,
            features_t,
            labels_t,
            class_names,
            args,
            staged_checkpoint,
        )
        core.COUNT = core.Counters()
        staged_stats, staged_checked, staged_reps, _ = (
            hdbscan_cluster_analysis_pipelined(
                core,
                features_t,
                labels_t,
                None,
                class_names,
                image_paths,
                DeterministicArbiter(),
                args,
                checkpoint_path=staged_checkpoint,
            )
        )

    assert seq_reps == pipe_reps, (seq_reps, pipe_reps)
    assert seq_checked == pipe_checked, (seq_checked, pipe_checked)
    assert normalize_stats(seq_stats) == normalize_stats(pipe_stats), (
        seq_stats,
        pipe_stats,
    )
    assert resumed_reps == pipe_reps
    assert resumed_checked == pipe_checked
    assert normalize_stats(resumed_stats) == normalize_stats(pipe_stats)
    assert cached_reps == pipe_reps
    assert cached_checked == pipe_checked
    assert normalize_stats(cached_stats) == normalize_stats(pipe_stats)
    assert staged_reps == pipe_reps
    assert staged_checked == pipe_checked
    assert normalize_stats(staged_stats) == normalize_stats(pipe_stats)
    print("PASS: sequential and pipelined representatives/statistics are identical")


if __name__ == "__main__":
    main()
