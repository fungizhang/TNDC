#!/usr/bin/env python3
"""Evaluate TNDC corrections against clean labels stored in a balanced bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--corrected-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bundle = torch.load(args.bundle, map_location="cpu")
    clean = bundle["clean_labels"].long()
    noisy = bundle["noisy_labels"].long()
    corrected = torch.tensor(
        json.loads(args.corrected_labels.read_text(encoding="utf-8")), dtype=torch.long
    )
    if not (len(clean) == len(noisy) == len(corrected)):
        raise RuntimeError("Label arrays have different lengths")

    per_class = []
    for class_id, name in enumerate(bundle["class_names"]):
        mask = noisy == class_id
        before = float((noisy[mask] == clean[mask]).float().mean())
        after = float((corrected[mask] == clean[mask]).float().mean())
        per_class.append(
            {
                "observed_class": class_id,
                "observed_name": name,
                "samples": int(mask.sum()),
                "before_accuracy": before,
                "after_accuracy": after,
                "gain_pp": 100.0 * (after - before),
            }
        )
    before = float((noisy == clean).float().mean())
    after = float((corrected == clean).float().mean())
    result = {
        "seed": bundle.get("meta", {}).get("sampling_seed"),
        "samples": len(clean),
        "per_class_samples": bundle.get("meta", {}).get("per_class"),
        "before_accuracy": before,
        "after_accuracy": after,
        "gain_pp": 100.0 * (after - before),
        "labels_changed": int((corrected != noisy).sum()),
        "per_class": per_class,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
