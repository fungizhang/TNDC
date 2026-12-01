#!/usr/bin/env python3
"""Slice extracted Clothing1M clean-train features to natural clean/noisy pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def read_mapping(path: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.rsplit(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed line {line_number} in {path}: {line!r}")
        mapping[fields[0]] = int(fields[1])
    return mapping


def to_clothing_key(image_path: str, dataset_root: Path) -> str:
    relative = Path(image_path).resolve().relative_to(dataset_root.resolve()).as_posix()
    return f"images/{relative}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-bundle", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--clean-labels", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--key-list", type=Path, required=True)
    parser.add_argument("--output-bundle", type=Path, required=True)
    parser.add_argument("--output-noisy-labels", type=Path, required=True)
    args = parser.parse_args()

    bundle = torch.load(args.feature_bundle, map_location="cpu")
    clean_map = read_mapping(args.clean_labels)
    noisy_map = read_mapping(args.noisy_labels)
    allowed = {
        line.strip() for line in args.key_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    selected_indices: list[int] = []
    selected_keys: list[str] = []
    natural_noisy: list[int] = []
    for index, image_path in enumerate(bundle["image_paths"]):
        key = to_clothing_key(image_path, args.dataset_root)
        if key in allowed and key in clean_map and key in noisy_map:
            expected_clean = clean_map[key]
            actual_clean = int(bundle["clean_labels"][index])
            if expected_clean != actual_clean:
                raise RuntimeError(
                    f"Clean-label mismatch for {key}: map={expected_clean}, bundle={actual_clean}"
                )
            selected_indices.append(index)
            selected_keys.append(key)
            natural_noisy.append(noisy_map[key])

    if len(selected_indices) != 24637:
        raise RuntimeError(f"Expected 24,637 natural pairs, found {len(selected_indices):,}")
    index_tensor = torch.tensor(selected_indices, dtype=torch.long)
    output = {
        "features": bundle["features"].index_select(0, index_tensor).contiguous(),
        "clean_labels": bundle["clean_labels"].index_select(0, index_tensor).long(),
        "image_paths": [bundle["image_paths"][index] for index in selected_indices],
        "class_names": list(bundle["class_names"]),
        "meta": {
            **bundle.get("meta", {}),
            "dataset": "clothing1m_natural_clean_noisy_pairs",
            "sample_count": len(selected_indices),
            "source_feature_bundle": str(args.feature_bundle),
            "official_key_list": str(args.key_list),
            "natural_noisy_accuracy": sum(
                int(clean_map[key] == noisy_map[key]) for key in selected_keys
            ) / len(selected_keys),
        },
    }
    args.output_bundle.parent.mkdir(parents=True, exist_ok=True)
    args.output_noisy_labels.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output_bundle)
    args.output_noisy_labels.write_text(
        json.dumps(natural_noisy) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {args.output_bundle}; pairs={len(selected_indices):,}; "
        f"natural noisy-label accuracy={output['meta']['natural_noisy_accuracy']:.6f}"
    )
    print(f"Wrote {args.output_noisy_labels}")


if __name__ == "__main__":
    main()
