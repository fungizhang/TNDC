#!/usr/bin/env python3
"""Generate matched-rate Non-NDC and NDC instance-dependent label noise.

Noise propensities are computed from 32x32 RGB pixels through fixed random
linear maps, following the standard synthetic IDN construction used in the
existing TNDC experiments. TNDC itself consumes separate DINOv2 features.

The two regimes have the same exact dataset-level corruption count:
  * non_ndc: approximately uniform per-class rates with capacity-constrained
    destination assignment, ensuring every observed class remains clean-led;
  * ndc: selected semantic source->target pairs receive concentrated,
    instance-dependent corruption while other class rates are adjusted to keep
    the same global rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax


def parse_pairs(text: str) -> dict[int, int]:
    pairs: dict[int, int] = {}
    if not text.strip():
        return pairs
    for item in text.split(","):
        source_text, target_text = item.split(":")
        source, target = int(source_text), int(target_text)
        if source == target:
            raise ValueError("NDC source and target classes must differ")
        if source in pairs:
            raise ValueError(f"Duplicate NDC source class: {source}")
        pairs[source] = target
    return pairs


def load_pixels(paths: list[str], cache: Path | None) -> np.ndarray:
    if cache is not None and cache.is_file():
        pixels = np.load(cache, mmap_mode="r")
        if pixels.shape[0] != len(paths):
            raise RuntimeError("Pixel cache length does not match feature bundle")
        return np.asarray(pixels)
    pixels = np.empty((len(paths), 3 * 32 * 32), dtype=np.float32)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
        pixels[index] = array.transpose(2, 0, 1).reshape(-1)
        if (index + 1) % max(1, len(paths) // 20) == 0:
            print(f"pixels {index + 1}/{len(paths)}")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, pixels)
    return pixels


def class_noise_counts(labels: np.ndarray, rates: np.ndarray, total_noise: int) -> np.ndarray:
    class_sizes = np.bincount(labels, minlength=len(rates))
    exact = class_sizes * rates
    counts = np.floor(exact).astype(int)
    counts = np.minimum(counts, class_sizes)
    remainder = total_noise - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(exact - counts))
        for class_id in order:
            if remainder == 0:
                break
            if counts[class_id] < class_sizes[class_id]:
                counts[class_id] += 1
                remainder -= 1
    elif remainder < 0:
        order = np.argsort(exact - counts)
        for class_id in order:
            if remainder == 0:
                break
            if counts[class_id] > 0:
                counts[class_id] -= 1
                remainder += 1
    if counts.sum() != total_noise:
        raise RuntimeError("Could not allocate the requested exact noise count")
    return counts


def make_logits(pixels: np.ndarray, labels: np.ndarray, class_count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    logits = np.empty((len(labels), class_count), dtype=np.float32)
    scale = 1.0 / np.sqrt(pixels.shape[1])
    for true_class in range(class_count):
        indices = np.flatnonzero(labels == true_class)
        weights = rng.standard_normal((pixels.shape[1], class_count), dtype=np.float32) * scale
        logits[indices] = pixels[indices] @ weights
        logits[indices, true_class] = -np.inf
    return logits


def select_corruptions(
    labels: np.ndarray,
    logits: np.ndarray,
    counts: np.ndarray,
    rng: np.random.Generator,
    forced_targets: dict[int, int] | None = None,
) -> np.ndarray:
    mask = np.zeros(len(labels), dtype=bool)
    for class_id, count in enumerate(counts):
        indices = np.flatnonzero(labels == class_id)
        if count == 0:
            continue
        if forced_targets and class_id in forced_targets:
            propensity = logits[indices, forced_targets[class_id]]
        else:
            propensity = np.max(logits[indices], axis=1)
        # Small seeded Gumbel term prevents a brittle deterministic top-k rule.
        priority = propensity + 0.05 * rng.gumbel(size=len(indices))
        selected = indices[np.argpartition(priority, -count)[-count:]]
        mask[selected] = True
    return mask


def assign_non_ndc(
    labels: np.ndarray,
    logits: np.ndarray,
    corrupt_mask: np.ndarray,
) -> np.ndarray:
    noisy = labels.copy()
    class_count = logits.shape[1]
    clean_counts = np.bincount(labels[~corrupt_mask], minlength=class_count)
    # Strict NDC compares the clean source against each *single* wrong source
    # in an observed-label row.  Capacity must therefore be tracked for every
    # (observed target, true source) transition, rather than capping the sum of
    # all incoming errors.  The latter makes any noise rate above 50%
    # artificially infeasible even when errors can be spread across sources.
    capacity = np.repeat(
        np.maximum(clean_counts - 1, 0)[:, None], class_count, axis=1
    )
    np.fill_diagonal(capacity, 0)
    if capacity.sum() < corrupt_mask.sum():
        raise RuntimeError(
            "Non-NDC construction is infeasible at this noise rate: total "
            "wrong-label capacity is smaller than the corruption count"
        )
    indices = np.flatnonzero(corrupt_mask)
    ranked = np.argsort(-logits[indices], axis=1)
    confidence = np.take_along_axis(logits[indices], ranked[:, :1], axis=1).ravel()
    for local_index in np.argsort(-confidence):
        sample = indices[local_index]
        for target in ranked[local_index]:
            source = int(labels[sample])
            if target != source and capacity[target, source] > 0:
                noisy[sample] = target
                capacity[target, source] -= 1
                break
        else:
            raise RuntimeError("Capacity-constrained non-NDC assignment failed")
    return noisy


def assign_ndc(
    labels: np.ndarray,
    logits: np.ndarray,
    corrupt_mask: np.ndarray,
    pairs: dict[int, int],
) -> np.ndarray:
    noisy = labels.copy()
    class_count = logits.shape[1]
    target_classes = set(pairs.values())
    clean_counts = np.bincount(labels[~corrupt_mask], minlength=class_count)
    # Non-target observed classes remain clean-led. Intended NDC targets have
    # no incoming cap because the paired source corruption must dominate them.
    capacity = np.repeat(
        np.maximum(clean_counts - 1, 0)[:, None], class_count, axis=1
    ).astype(np.int64)
    np.fill_diagonal(capacity, 0)
    capacity[list(target_classes), :] = len(labels)

    forced_samples = []
    free_samples = []
    for sample in np.flatnonzero(corrupt_mask):
        source = int(labels[sample])
        if source in pairs:
            forced_samples.append(sample)
            noisy[sample] = pairs[source]
        else:
            free_samples.append(sample)

    free_indices = np.asarray(free_samples, dtype=np.int64)
    ranked = np.argsort(-logits[free_indices], axis=1)
    confidence = np.take_along_axis(logits[free_indices], ranked[:, :1], axis=1).ravel()
    for local_index in np.argsort(-confidence):
        sample = int(free_indices[local_index])
        for target in ranked[local_index]:
            source = int(labels[sample])
            if target != source and capacity[target, source] > 0:
                noisy[sample] = target
                capacity[target, source] -= 1
                break
        else:
            raise RuntimeError("Capacity-constrained NDC assignment failed")
    return noisy


def audit(clean: np.ndarray, noisy: np.ndarray, class_names: list[str]) -> dict:
    class_count = len(class_names)
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    for true_label, observed_label in zip(clean, noisy):
        matrix[observed_label, true_label] += 1
    rows = []
    for observed in range(class_count):
        row = matrix[observed]
        wrong = row.copy()
        wrong[observed] = -1
        dominant_wrong = int(np.argmax(wrong))
        rows.append({
            "observed_class": observed,
            "observed_name": class_names[observed],
            "samples": int(row.sum()),
            "correct_count": int(row[observed]),
            "dominant_wrong_class": dominant_wrong,
            "dominant_wrong_name": class_names[dominant_wrong],
            "dominant_wrong_count": int(row[dominant_wrong]),
            "margin": int(row[observed] - row[dominant_wrong]),
            "strict_ndc": bool(row[observed] < row[dominant_wrong]),
        })
    return {
        "noise_rate": float(np.mean(clean != noisy)),
        "strict_ndc_count": sum(row["strict_ndc"] for row in rows),
        "strict_ndc_classes": [row["observed_name"] for row in rows if row["strict_ndc"]],
        "classes": rows,
        "transition_counts_observed_by_true": matrix.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--noise-rate", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ndc-pairs", required=True, help="source:target pairs, comma separated")
    parser.add_argument("--ndc-source-rate", type=float, default=0.9)
    parser.add_argument("--pixel-cache", type=Path)
    args = parser.parse_args()

    bundle = torch.load(args.feature_bundle, map_location="cpu")
    paths = list(bundle["image_paths"])
    clean = np.asarray(bundle["clean_labels"], dtype=np.int64)
    class_names = list(bundle["class_names"])
    class_count = len(class_names)
    pairs = parse_pairs(args.ndc_pairs)
    if any(source >= class_count or target >= class_count for source, target in pairs.items()):
        raise ValueError("An NDC pair contains an out-of-range class")
    pixels = load_pixels(paths, args.pixel_cache)
    logits = make_logits(pixels, clean, class_count, args.seed)
    total_noise = int(round(args.noise_rate * len(clean)))

    # Non-NDC: equal class rates, then exact global-count correction.
    non_rates = np.full(class_count, args.noise_rate, dtype=float)
    non_counts = class_noise_counts(clean, non_rates, total_noise)
    non_mask = select_corruptions(clean, logits, non_counts, np.random.default_rng(args.seed + 1))
    non_labels = assign_non_ndc(clean, logits, non_mask)

    # NDC: concentrate corruption in selected source classes and compensate in
    # all remaining classes so the global corruption count remains identical.
    class_sizes = np.bincount(clean, minlength=class_count)
    source_classes = sorted(pairs)
    source_samples = int(class_sizes[source_classes].sum())
    other_samples = len(clean) - source_samples
    other_rate = (total_noise - args.ndc_source_rate * source_samples) / other_samples
    if not 0 <= other_rate <= 1:
        raise ValueError(
            f"Infeasible NDC rates: source_rate={args.ndc_source_rate}, "
            f"compensating other_rate={other_rate:.4f}"
        )
    ndc_rates = np.full(class_count, other_rate, dtype=float)
    ndc_rates[source_classes] = args.ndc_source_rate
    ndc_counts = class_noise_counts(clean, ndc_rates, total_noise)
    ndc_mask = select_corruptions(
        clean, logits, ndc_counts, np.random.default_rng(args.seed + 2), pairs
    )
    ndc_labels = assign_ndc(clean, logits, ndc_mask, pairs)

    non_audit = audit(clean, non_labels, class_names)
    ndc_audit = audit(clean, ndc_labels, class_names)
    if non_audit["strict_ndc_count"] != 0:
        raise RuntimeError("The Non-NDC variant unexpectedly contains an NDC")
    if ndc_audit["strict_ndc_count"] == 0:
        raise RuntimeError("The NDC variant failed to produce any strict NDC")
    if int(np.sum(non_labels != clean)) != int(np.sum(ndc_labels != clean)):
        raise RuntimeError("The paired regimes do not have identical corruption counts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = bundle.get("meta", {}).get("dataset", args.feature_bundle.stem)
    for regime, labels, report in [
        ("non_ndc", non_labels, non_audit), ("ndc", ndc_labels, ndc_audit)
    ]:
        (args.output_dir / f"{prefix}_idn_{args.noise_rate}_{regime}_seed{args.seed}.json").write_text(
            json.dumps(labels.tolist()) + "\n", encoding="utf-8"
        )
        report.update({
            "dataset": prefix,
            "seed": args.seed,
            "requested_noise_rate": args.noise_rate,
            "ndc_pairs": pairs if regime == "ndc" else {},
            "class_noise_counts": (ndc_counts if regime == "ndc" else non_counts).tolist(),
            "class_noise_rates": (ndc_rates if regime == "ndc" else non_rates).tolist(),
        })
        (args.output_dir / f"{prefix}_idn_{args.noise_rate}_{regime}_seed{args.seed}_stats.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps({"non_ndc": non_audit, "ndc": ndc_audit}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
