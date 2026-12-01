#!/usr/bin/env python3
"""Build clean, image-aligned manifests for controlled real-image IDN studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CLOTHING1M_NAMES = [
    "T-shirt", "shirt", "knitwear", "chiffon", "sweater", "hoodie",
    "windbreaker", "jacket", "down coat", "suit", "shawl", "dress",
    "vest", "underwear",
]

WEBVISION50_NAMES = [
    "tench", "goldfish", "great white shark", "tiger shark", "hammerhead shark",
    "electric ray", "stingray", "cock", "hen", "ostrich", "brambling",
    "goldfinch", "house finch", "junco", "indigo bunting", "robin", "bulbul",
    "jay", "magpie", "chickadee", "water ouzel", "kite", "bald eagle",
    "vulture", "great grey owl", "European fire salamander", "common newt",
    "eft", "spotted salamander", "axolotl", "bullfrog", "tree frog",
    "tailed frog", "loggerhead turtle", "leatherback turtle", "mud turtle",
    "terrapin", "box turtle", "banded gecko", "common iguana",
    "American chameleon", "whiptail lizard", "agama", "frilled lizard",
    "alligator lizard", "Gila monster", "green lizard", "African chameleon",
    "Komodo dragon", "African crocodile",
]


def read_mapping(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, value = line.rsplit(maxsplit=1)
            result[key] = int(value)
    return result


def clothing_manifest(root: Path) -> dict:
    labels = read_mapping(root / "clean_label_kv.txt")
    keys = [line.strip() for line in (root / "clean_train_key_list.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    missing_labels = [key for key in keys if key not in labels]
    if missing_labels:
        raise RuntimeError(f"Missing clean labels for {len(missing_labels)} clean-train keys")
    image_paths = [str(root / key.removeprefix("images/")) for key in keys]
    return {
        "dataset": "clothing1m_clean_train",
        "image_paths": image_paths,
        "clean_labels": [labels[key] for key in keys],
        "class_names": CLOTHING1M_NAMES,
        "source": str(root),
    }


def webvision_manifest(root: Path, num_classes: int) -> dict:
    image_paths: list[str] = []
    clean_labels: list[int] = []
    filelist = root / "info" / "val_filelist.txt"
    for line in filelist.read_text(encoding="utf-8").splitlines():
        key, label_text = line.split()
        label = int(label_text)
        if label < num_classes:
            image_paths.append(str(root / "val_images_256" / key))
            clean_labels.append(label)
    return {
        "dataset": f"webvision_clean_val_{num_classes}",
        "image_paths": image_paths,
        "clean_labels": clean_labels,
        "class_names": WEBVISION50_NAMES[:num_classes],
        "source": str(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["clothing1m", "webvision"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-file-check", action="store_true")
    args = parser.parse_args()

    payload = (
        clothing_manifest(args.root)
        if args.dataset == "clothing1m"
        else webvision_manifest(args.root, args.num_classes)
    )
    if len(payload["image_paths"]) != len(payload["clean_labels"]):
        raise RuntimeError("Image/label length mismatch")
    if not args.skip_file_check:
        missing = [path for path in payload["image_paths"] if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} manifest images are missing; first={missing[0]}")

    counts = [0] * len(payload["class_names"])
    for label in payload["clean_labels"]:
        counts[label] += 1
    payload["class_counts"] = counts
    payload["sample_count"] = len(payload["image_paths"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["dataset", "sample_count", "class_counts"]}, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
