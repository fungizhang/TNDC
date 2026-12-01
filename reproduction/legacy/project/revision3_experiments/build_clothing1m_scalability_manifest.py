#!/usr/bin/env python3
"""Build a nested, class-interleaved manifest of all Clothing1M noisy data."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path


CLASS_NAMES = [
    "T-shirt", "shirt", "knitwear", "chiffon", "sweater", "hoodie",
    "windbreaker", "jacket", "down coat", "suit", "shawl", "dress",
    "vest", "underwear",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-file-check", action="store_true")
    args = parser.parse_args()

    noisy_map = {}
    for line in (args.root / "noisy_label_kv.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, label = line.rsplit(maxsplit=1)
            noisy_map[key] = int(label)
    buckets = [deque() for _ in CLASS_NAMES]
    for key in (args.root / "noisy_train_key_list.txt").read_text(encoding="utf-8").splitlines():
        key = key.strip()
        if key in noisy_map:
            buckets[noisy_map[key]].append(key)

    # Round-robin ordering makes the prefixes used by the 64K--512K scale
    # curve approximately class-balanced while retaining every sample at 1M.
    ordered_keys: list[str] = []
    remaining = sum(map(len, buckets))
    while remaining:
        for bucket in buckets:
            if bucket:
                ordered_keys.append(bucket.popleft())
                remaining -= 1

    paths = [str(args.root / key.removeprefix("images/")) for key in ordered_keys]
    labels = [noisy_map[key] for key in ordered_keys]
    if not args.skip_file_check:
        missing = [path for path in paths if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} images; first={missing[0]}")
    counts = [0] * len(CLASS_NAMES)
    for label in labels:
        counts[label] += 1
    payload = {
        "dataset": "clothing1m_noisy_full_interleaved",
        "image_paths": paths,
        "noisy_labels": labels,
        "class_names": CLASS_NAMES,
        "class_counts": counts,
        "sample_count": len(paths),
        "source": str(args.root),
        "ordering": "deterministic class round-robin; nested scale prefixes",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(paths), "class_counts": counts}, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
