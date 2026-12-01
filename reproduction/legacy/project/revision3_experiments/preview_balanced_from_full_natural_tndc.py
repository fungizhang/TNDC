#!/usr/bin/env python3
"""Preview balanced-subset accuracy using labels corrected in the full-pair run."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-pattern", required=True)
    parser.add_argument("--full-corrected-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    full_corrected = torch.tensor(
        json.loads(args.full_corrected_labels.read_text(encoding="utf-8")), dtype=torch.long
    )
    runs = []
    for filename in sorted(glob.glob(args.bundle_pattern)):
        bundle = torch.load(filename, map_location="cpu")
        indices = bundle["source_indices"].long()
        clean = bundle["clean_labels"].long()
        noisy = bundle["noisy_labels"].long()
        corrected = full_corrected[indices]
        before = float((noisy == clean).float().mean())
        after = float((corrected == clean).float().mean())
        runs.append({
            "seed": bundle["meta"]["sampling_seed"],
            "before_accuracy": before,
            "after_accuracy": after,
            "gain_pp": 100.0 * (after - before),
        })
    gains = np.asarray([run["gain_pp"] for run in runs])
    result = {
        "status": "post_hoc_preview_from_full_24637_run_not_balanced_rerun",
        "runs": runs,
        "gain_pp_mean": float(gains.mean()),
        "gain_pp_std": float(gains.std(ddof=1)),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
