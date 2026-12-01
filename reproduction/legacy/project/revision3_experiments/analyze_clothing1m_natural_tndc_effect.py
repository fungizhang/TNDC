#!/usr/bin/env python3
"""Compare natural Clothing1M noisy and TNDC labels by observed noisy class."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-bundle", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--corrected-labels", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    bundle = torch.load(args.pair_bundle, map_location="cpu")
    clean = bundle["clean_labels"].long()
    noisy = torch.tensor(json.loads(args.noisy_labels.read_text(encoding="utf-8"))).long()
    corrected = torch.tensor(json.loads(args.corrected_labels.read_text(encoding="utf-8"))).long()
    names = list(bundle["class_names"])
    if not (len(clean) == len(noisy) == len(corrected)):
        raise RuntimeError("Label arrays have different lengths")

    rows = []
    for observed, name in enumerate(names):
        mask = noisy == observed
        total = int(mask.sum())
        before_correct = int((noisy[mask] == clean[mask]).sum())
        after_correct = int((corrected[mask] == clean[mask]).sum())
        rows.append({
            "observed_class": observed,
            "observed_name": name,
            "samples": total,
            "before_correct": before_correct,
            "before_accuracy": before_correct / total,
            "after_correct": after_correct,
            "after_accuracy": after_correct / total,
            "gain_pp": 100 * (after_correct - before_correct) / total,
            "labels_changed": int((corrected[mask] != noisy[mask]).sum()),
        })

    summary = {
        "samples": len(clean),
        "before_accuracy": float((noisy == clean).float().mean()),
        "after_accuracy": float((corrected == clean).float().mean()),
        "gain_pp": 100 * float(
            (corrected == clean).float().mean() - (noisy == clean).float().mean()
        ),
        "labels_changed": int((corrected != noisy).sum()),
        "by_observed_noisy_class": rows,
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with args.output_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
