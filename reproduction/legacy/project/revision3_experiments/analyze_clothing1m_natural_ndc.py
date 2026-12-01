#!/usr/bin/env python3
"""Analyze natural Noise-Dominant Classes in paired Clothing1M labels.

The script uses only samples that have both an original noisy label and a
manually verified clean label. Rows of the transition matrix correspond to
observed/noisy classes and columns correspond to verified/true classes, which
matches the NDC definition used by TNDC.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_mapping(path: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            fields = line.rsplit(maxsplit=1)
            if len(fields) != 2:
                raise ValueError(f"Malformed line {line_number} in {path}: {line!r}")
            key, label_text = fields
            mapping[key] = int(label_text)
    return mapping


def read_categories(path: Path | None, class_count: int) -> list[str]:
    if path is None:
        return [str(index) for index in range(class_count)]
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != class_count:
        raise ValueError(
            f"Expected {class_count} category names in {path}, found {len(names)}"
        )
    return names


def read_key_list(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-labels", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--categories", type=Path)
    parser.add_argument(
        "--key-list",
        type=Path,
        help="Optional official split list used to restrict the paired-label audit.",
    )
    parser.add_argument("--class-count", type=int, default=14)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    clean = read_mapping(args.clean_labels)
    noisy = read_mapping(args.noisy_labels)
    paired_key_set = clean.keys() & noisy.keys()
    allowed_keys = read_key_list(args.key_list) if args.key_list else None
    if allowed_keys is not None:
        paired_key_set &= allowed_keys
    paired_keys = sorted(paired_key_set)
    if not paired_keys:
        raise RuntimeError("No overlapping samples were found between clean and noisy maps")

    categories = read_categories(args.categories, args.class_count)
    matrix = [[0 for _ in range(args.class_count)] for _ in range(args.class_count)]
    for key in paired_keys:
        observed = noisy[key]
        verified = clean[key]
        if not (0 <= observed < args.class_count and 0 <= verified < args.class_count):
            raise ValueError(f"Out-of-range label for {key}: noisy={observed}, clean={verified}")
        matrix[observed][verified] += 1

    rows = []
    for observed, counts in enumerate(matrix):
        total = sum(counts)
        correct = counts[observed]
        wrong_candidates = [(count, true_class) for true_class, count in enumerate(counts) if true_class != observed]
        max_wrong, dominant_wrong_class = max(wrong_candidates)
        strict_ndc = correct < max_wrong
        margin_count = correct - max_wrong
        rows.append(
            {
                "observed_class": observed,
                "observed_name": categories[observed],
                "paired_samples": total,
                "correct_count": correct,
                "correct_fraction": correct / total if total else None,
                "dominant_wrong_class": dominant_wrong_class,
                "dominant_wrong_name": categories[dominant_wrong_class],
                "dominant_wrong_count": max_wrong,
                "dominant_wrong_fraction": max_wrong / total if total else None,
                "ndc_margin_count": margin_count,
                "ndc_margin_fraction": margin_count / total if total else None,
                "strict_ndc": strict_ndc,
            }
        )

    paired_correct = sum(clean[key] == noisy[key] for key in paired_keys)
    summary = {
        "clean_mapping_size": len(clean),
        "noisy_mapping_size": len(noisy),
        "paired_sample_count": len(paired_keys),
        "key_list": str(args.key_list) if args.key_list else None,
        "key_list_size": len(allowed_keys) if allowed_keys is not None else None,
        "paired_label_accuracy": paired_correct / len(paired_keys),
        "paired_label_error_rate": 1.0 - paired_correct / len(paired_keys),
        "strict_ndc_count": sum(row["strict_ndc"] for row in rows),
        "strict_ndc_classes": [row["observed_name"] for row in rows if row["strict_ndc"]],
        "orientation": "rows=observed/noisy labels, columns=verified/clean labels",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "classes": rows, "transition_counts": matrix}
    (args.output_dir / "clothing1m_natural_ndc.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_path = args.output_dir / "clothing1m_natural_ndc_by_class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    markdown_lines = [
        "# Clothing1M natural NDC audit",
        "",
        f"- Paired samples: {summary['paired_sample_count']:,}",
        f"- Paired noisy-label accuracy: {100 * summary['paired_label_accuracy']:.2f}%",
        f"- Paired noisy-label error rate: {100 * summary['paired_label_error_rate']:.2f}%",
        f"- Strict NDC classes: {summary['strict_ndc_count']}/{args.class_count}",
        "",
        "| Observed class | Paired n | Correct | Largest wrong class | Largest wrong | NDC margin | Strict NDC |",
        "|---|---:|---:|---|---:|---:|:---:|",
    ]
    for row in rows:
        markdown_lines.append(
            "| {observed_name} | {paired_samples:,} | {correct_fraction:.2%} | "
            "{dominant_wrong_name} | {dominant_wrong_fraction:.2%} | "
            "{ndc_margin_fraction:+.2%} | {strict_ndc} |".format(**row)
        )
    (args.output_dir / "clothing1m_natural_ndc.md").write_text(
        "\n".join(markdown_lines) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {args.output_dir / 'clothing1m_natural_ndc.json'}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
