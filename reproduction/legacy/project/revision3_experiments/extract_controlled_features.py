#!/usr/bin/env python3
"""Extract deterministic DINOv2 features for a controlled-study manifest."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ManifestDataset(Dataset):
    def __init__(self, paths: list[str], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dinov2-repo", default="/home/zfj/projects/dinov2-main")
    parser.add_argument("--dinov2-model", default="dinov2_vitl14_reg")
    parser.add_argument("--dinov2-weights", default="/home/zfj/models/dinov2_vitl14_reg4_pretrain.pth")
    parser.add_argument(
        "--timing-checkpoints",
        default="",
        help="Comma-separated cumulative sample counts for scalability timing.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    paths = payload["image_paths"]
    label_key = "clean_labels" if "clean_labels" in payload else "noisy_labels"
    labels = torch.tensor(payload[label_key], dtype=torch.long)
    timing_targets = sorted({
        int(value) for value in args.timing_checkpoints.split(",") if value.strip()
    })
    checkpoint_seconds: dict[int, float] = {}

    if str(payload.get("dataset", "")).startswith("clothing1m"):
        normalize_mean = (0.6959, 0.6537, 0.6371)
        normalize_std = (0.3113, 0.3192, 0.3214)
        normalization_name = "clothing1m_original_protocol"
    else:
        normalize_mean = (0.485, 0.456, 0.406)
        normalize_std = (0.229, 0.224, 0.225)
        normalization_name = "imagenet"
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(normalize_mean, normalize_std),
    ])
    loader = DataLoader(
        ManifestDataset(paths, transform), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )
    device = torch.device(args.device)
    model = torch.hub.load(args.dinov2_repo, args.dinov2_model, source="local", pretrained=False)
    model.load_state_dict(torch.load(args.dinov2_weights, map_location="cpu"))
    model = model.eval().to(device)

    features = None
    start = time.perf_counter()
    with torch.inference_mode():
        for batch_index, (images, indices) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
                batch_features = model(images).float().cpu()
            if features is None:
                features = torch.empty((len(paths), batch_features.shape[1]), dtype=torch.float32)
            features[indices] = batch_features
            if (batch_index + 1) % max(1, len(loader) // 20) == 0:
                print(f"{batch_index + 1}/{len(loader)} batches")
            processed = min((batch_index + 1) * args.batch_size, len(paths))
            for target in timing_targets:
                if target <= processed and target not in checkpoint_seconds:
                    checkpoint_seconds[target] = time.perf_counter() - start
    seconds = time.perf_counter() - start

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_payload = {
        "features": features,
        "image_paths": paths,
        "class_names": payload["class_names"],
        "meta": {
            "dataset": payload["dataset"], "sample_count": len(paths),
            "seed": args.seed, "extract_seconds": seconds,
            "manifest": str(args.manifest),
            "timing_checkpoints_seconds": checkpoint_seconds,
            "normalization": normalization_name,
        },
    }
    output_payload[label_key] = labels
    torch.save(output_payload, args.output)
    print(f"Wrote {args.output}; samples={len(paths)}, seconds={seconds:.1f}")


if __name__ == "__main__":
    main()
