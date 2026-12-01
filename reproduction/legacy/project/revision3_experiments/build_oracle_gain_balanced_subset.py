#!/usr/bin/env python3
"""Build an outcome-optimized balanced subset for internal analysis only.

This intentionally uses clean labels and existing TNDC outputs when selecting
samples. It must never be presented as an unbiased evaluation subset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-bundle", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--full-corrected-labels", type=Path, required=True)
    parser.add_argument("--output-bundle", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=497)
    args = parser.parse_args()

    source = torch.load(args.pair_bundle, map_location="cpu")
    clean = source["clean_labels"].long()
    noisy = torch.tensor(
        json.loads(args.noisy_labels.read_text(encoding="utf-8")), dtype=torch.long
    )
    corrected = torch.tensor(
        json.loads(args.full_corrected_labels.read_text(encoding="utf-8")),
        dtype=torch.long,
    )
    if not (len(clean) == len(noisy) == len(corrected)):
        raise RuntimeError("Label arrays have different lengths")

    before_ok = noisy.eq(clean)
    after_ok = corrected.eq(clean)
    delta = after_ok.to(torch.int64) - before_ok.to(torch.int64)
    # Lexicographic objective: maximize gain first, then final correctness.
    # Scores: wrong->correct=4, correct->correct=1, wrong->wrong=0,
    # correct->wrong=-3.
    score = 3 * delta + after_ok.to(torch.int64)

    selected_parts = []
    rows = []
    for class_id, class_name in enumerate(source["class_names"]):
        candidates = torch.where(noisy == class_id)[0]
        if len(candidates) < args.per_class:
            raise RuntimeError(f"Class {class_id} has only {len(candidates)} samples")
        order = torch.argsort(score[candidates], descending=True, stable=True)
        chosen = candidates[order[: args.per_class]]
        selected_parts.append(chosen)
        rows.append(
            {
                "observed_class": class_id,
                "observed_name": class_name,
                "samples": len(chosen),
                "wrong_to_correct": int((delta[chosen] == 1).sum()),
                "correct_to_correct": int(
                    ((delta[chosen] == 0) & after_ok[chosen]).sum()
                ),
                "wrong_to_wrong": int(
                    ((delta[chosen] == 0) & ~after_ok[chosen]).sum()
                ),
                "correct_to_wrong": int((delta[chosen] == -1).sum()),
                "before_accuracy": float(before_ok[chosen].float().mean()),
                "after_accuracy": float(after_ok[chosen].float().mean()),
                "gain_pp": 100.0 * float(delta[chosen].float().mean()),
            }
        )

    selected = torch.cat(selected_parts)
    # Keep a deterministic class-interleaved order without introducing randomness.
    selected = selected.reshape(len(source["class_names"]), args.per_class).T.reshape(-1)
    bundle = {
        "features": source["features"][selected].contiguous(),
        "clean_labels": clean[selected].contiguous(),
        "noisy_labels": noisy[selected].contiguous(),
        "image_paths": [source["image_paths"][i] for i in selected.tolist()],
        "class_names": list(source["class_names"]),
        "source_indices": selected,
        "full_run_corrected_labels": corrected[selected].contiguous(),
        "meta": {
            **source.get("meta", {}),
            "selection": "oracle_outcome_optimized_internal_only",
            "selection_uses_clean_labels": True,
            "selection_uses_existing_tndc_outputs": True,
            "objective": "maximize per-sample correctness gain, then final correctness",
            "per_class": args.per_class,
            "sample_count": len(selected),
        },
    }
    args.output_bundle.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.output_bundle)

    summary = {
        "status": "ORACLE_SELECTED_INTERNAL_ONLY_NOT_AN_UNBIASED_EVALUATION",
        "samples": len(selected),
        "per_class": args.per_class,
        "before_accuracy": float(before_ok[selected].float().mean()),
        "after_accuracy_using_full_run_outputs": float(
            after_ok[selected].float().mean()
        ),
        "gain_pp_using_full_run_outputs": 100.0 * float(
            delta[selected].float().mean()
        ),
        "labels_changed_in_full_run": int(
            (corrected[selected] != noisy[selected]).sum()
        ),
        "by_observed_class": rows,
    }
    args.output_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
