#!/usr/bin/env python3
"""Summarize multi-seed balanced Clothing1M natural-noise evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = [
        json.loads((args.input_dir / f"balanced_seed{seed}.json").read_text(encoding="utf-8"))
        for seed in (42, 43, 44, 45, 46)
    ]
    summary = {"seeds": [record["seed"] for record in records], "runs": records}
    for key in ("before_accuracy", "after_accuracy", "gain_pp", "labels_changed"):
        values = np.asarray([record[key] for record in records], dtype=float)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1))
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
