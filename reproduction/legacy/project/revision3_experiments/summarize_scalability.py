#!/usr/bin/env python3
"""Collect nested Clothing1M scalability runs into CSV and JSON tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SIZES = (64000, 128000, 256000, 512000, 1000000)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for size in SIZES:
        stats_path = (
            args.results_dir / "outputs" /
            f"stats_clothing1m_real_0.0_seed42_scale_{size}.json"
        )
        if not stats_path.exists():
            rows.append({"samples": size, "status": "pending"})
            continue
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        run_args = payload["args"]
        timing = payload["timing"]
        results = payload["results"]
        rows.append({
            "samples": size,
            "status": "complete",
            "feature_seconds": run_args.get("feature_extraction_seconds"),
            "tndc_total_seconds": timing.get("total_seconds"),
            "cluster_seconds": timing.get("cluster_seconds"),
            "mllm_seconds": timing.get("mllm_seconds"),
            "reassign_seconds": timing.get("reassign_seconds"),
            "mllm_checked_samples": timing.get("mllm_calls"),
            "labels_changed": results.get("n_labels_changed"),
            "open_set_count": results.get("open_set_count"),
        })

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    csv_path = args.output_prefix.with_suffix(".csv")
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
