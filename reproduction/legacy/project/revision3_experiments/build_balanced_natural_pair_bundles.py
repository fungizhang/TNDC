#!/usr/bin/env python3
"""Build class-balanced Clothing1M natural clean/noisy pair bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-bundle", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=497)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    source = torch.load(args.pair_bundle, map_location="cpu")
    noisy = torch.tensor(
        json.loads(args.noisy_labels.read_text(encoding="utf-8")), dtype=torch.long
    )
    clean = source["clean_labels"].long()
    features = source["features"]
    paths = list(source["image_paths"])
    names = list(source["class_names"])
    if not (len(noisy) == len(clean) == len(features) == len(paths)):
        raise RuntimeError("Natural-pair arrays have different lengths")

    counts = torch.bincount(noisy, minlength=len(names))
    if int(counts.min()) < args.per_class:
        raise ValueError(
            f"Requested {args.per_class} per class, but minimum count is {int(counts.min())}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for seed in args.seeds:
        generator = torch.Generator().manual_seed(seed)
        selected = []
        for class_id in range(len(names)):
            candidates = torch.where(noisy == class_id)[0]
            order = torch.randperm(len(candidates), generator=generator)
            selected.append(candidates[order[: args.per_class]])
        indices = torch.cat(selected)
        # Shuffle the concatenated subset so downstream processing cannot depend on class blocks.
        indices = indices[torch.randperm(len(indices), generator=generator)]

        bundle = {
            "features": features[indices].contiguous(),
            "clean_labels": clean[indices].contiguous(),
            "noisy_labels": noisy[indices].contiguous(),
            "image_paths": [paths[i] for i in indices.tolist()],
            "class_names": names,
            "source_indices": indices,
            "meta": {
                **source.get("meta", {}),
                "balanced_by": "observed_natural_noisy_label",
                "per_class": args.per_class,
                "sample_count": len(indices),
                "sampling_seed": seed,
                "source_pair_bundle": str(args.pair_bundle),
            },
        }
        output = args.output_dir / f"clothing1m_natural_balanced_497x14_seed{seed}.pth"
        torch.save(bundle, output)
        actual = torch.bincount(bundle["noisy_labels"], minlength=len(names)).tolist()
        if actual != [args.per_class] * len(names):
            raise RuntimeError(f"Balance validation failed for seed {seed}: {actual}")
        manifest.append({"seed": seed, "path": str(output), "counts": actual})
        print(f"seed={seed} samples={len(indices)} counts={actual} output={output}")

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
