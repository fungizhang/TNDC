"""
Time LRA's pre-correction pass on CIFAR-10 / CIFAR-100 / mini-WebVision.

LRA uses pre-trained CLIP features so it CAN produce a pre-correction label
on the very first epoch — no warm-up needed. The corrector is a single call
to `sample_knn_labels` (4_LRA/utils/knn_utils.py): for each query sample
LRA retrieves K nearest neighbours in the CLIP feature space and randomly
samples a label from the K+1 labels (K neighbours + the noisy label itself).

LRA invokes `sample_knn_labels` per-batch inside the inner training loop,
exactly like DLD. So the natural unit is one full pass over the training
set, identical to the DLD timing convention.

Usage (CIFAR-10):
    python time_lra_precorrection.py \
        --dataset cifar10 \
        --feature_file /mnt/zfj/dataset/cifar-10-batches-py/fp_embed_train_cifar_clip.npy \
        --batch_size 256 --k 10 --n_class 10

Usage (CIFAR-100):
    python time_lra_precorrection.py \
        --dataset cifar100 \
        --feature_file /mnt/zfj/dataset/cifar-100-python/fp_embed_train_cifar_clip.npy \
        --batch_size 256 --k 10 --n_class 100

Usage (mini-WebVision):
    python time_lra_precorrection.py \
        --dataset webvision \
        --feature_file /mnt/zfj/dataset/others/fp_embed_train_webvision.npy \
        --noisy_label_file /mnt/zfj/dataset/others/train_labels_webvision.npy \
        --batch_size 256 --k 50 --n_class 50

Output: stdout + JSON at results/timing_lra_{dataset}.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def add_lra_to_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, '..', '4_LRA', 'utils'),
        os.path.join(here, '4_LRA', 'utils'),
        '/mnt/zfj/projects/paper1/TNDC-main/4_LRA/utils',
    ]
    for c in candidates:
        if os.path.isdir(c):
            sys.path.insert(0, c)
            return c
    raise FileNotFoundError(
        "Could not locate 4_LRA/utils. Edit `add_lra_to_path` or run from "
        "the TNDC-main directory."
    )


def load_features(feature_file, device):
    if feature_file.endswith('.npy'):
        x = torch.tensor(np.load(feature_file)).to(device).float()
    else:
        x = torch.load(feature_file, map_location=device)
        if isinstance(x, np.ndarray):
            x = torch.tensor(x).to(device)
        if isinstance(x, dict) and 'features' in x:
            x = x['features'].to(device)
        x = x.float()
    return x


def load_labels(label_file, n_samples, n_class, device):
    if label_file is not None and os.path.exists(label_file):
        # 按内容判断格式，不依赖后缀:
        # JSON 文件首字符是 '[' 或 '{'，NPY 文件首 6 字节是 b'\x93NUMPY'
        with open(label_file, 'rb') as f:
            head = f.read(8)
        if head.startswith(b'\x93NUMPY'):
            y = torch.tensor(np.load(label_file), dtype=torch.long).to(device)
        elif head[:1] in (b'[', b'{'):
            with open(label_file, 'r') as f:
                y = torch.tensor(json.load(f), dtype=torch.long).to(device)
        else:
            y = torch.load(label_file, map_location=device,
                           weights_only=False).long()
        print(f"[load] noisy labels: {label_file} ({y.shape[0]} samples)")
        return y
    rng = np.random.default_rng(42)
    y = torch.tensor(rng.integers(0, n_class, size=n_samples), dtype=torch.long
                     ).to(device)
    print(f"[load] noisy labels: random fallback (timing only)")
    return y

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='cifar10',
                   choices=['cifar10', 'cifar100', 'webvision', 'clothing1m'])
    p.add_argument('--feature_file', type=str, required=True,
                   help='Single feature file (.npy or .pth) of pretrained '
                        'CLIP embeddings for the full training set.')
    p.add_argument('--noisy_label_file', type=str, default=None,
                   help='Optional path to noisy labels (.npy / .json).')
    p.add_argument('--n_class', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=256,
                   help="Match LRA's training batch size.")
    p.add_argument('--k', type=int, default=10,
                   help="LRA's K-NN parameter (default 10 for CIFAR, 50 for WebVision).")
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--n_warmup_batches', type=int, default=3)
    p.add_argument('--output', type=str, default=None)
    args = p.parse_args()

    if args.output is None:
        args.output = f'results/timing_lra_{args.dataset}.json'

    lra_utils_dir = add_lra_to_path()
    print(f"[setup] LRA utils: {lra_utils_dir}")
    print(f"[setup] device:    {args.device}")
    from knn_utils import sample_knn_labels

    device = torch.device(args.device)

    # ----- feature loading -----
    t0 = time.perf_counter()
    train_embed = load_features(args.feature_file, device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_load = time.perf_counter() - t0
    N = train_embed.shape[0]
    print(f"[load] features: {tuple(train_embed.shape)}")
    print(f"[load] feature loading: {t_load:.2f} s")

    noisy_labels = load_labels(args.noisy_label_file, N, args.n_class, device)

    # ----- one full pass -----
    indices = torch.arange(N, device=device)
    bs = args.batch_size
    n_batches = (N + bs - 1) // bs

    print(f"\n[warmup] {args.n_warmup_batches} batches ...")
    for i in range(min(args.n_warmup_batches, n_batches)):
        s = i * bs
        e = min(s + bs, N)
        b = indices[s:e]
        _ = sample_knn_labels(
            query_embd=train_embed[b], y_query=noisy_labels[b],
            prior_embd=train_embed, labels=noisy_labels,
            k=args.k, n_class=args.n_class, weighted=True,
        )
    if device.type == 'cuda':
        torch.cuda.synchronize()

    print(f"\n[time] running one full pre-correction pass over {N} samples "
          f"in {n_batches} batches of {bs} ...")
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    per_batch_times = []
    for i in range(n_batches):
        s = i * bs
        e = min(s + bs, N)
        b = indices[s:e]

        if device.type == 'cuda':
            torch.cuda.synchronize()
        tb0 = time.perf_counter()
        _ = sample_knn_labels(
            query_embd=train_embed[b], y_query=noisy_labels[b],
            prior_embd=train_embed, labels=noisy_labels,
            k=args.k, n_class=args.n_class, weighted=True,
        )
        if device.type == 'cuda':
            torch.cuda.synchronize()
        per_batch_times.append(time.perf_counter() - tb0)

        if (i + 1) % max(1, n_batches // 10) == 0:
            print(f"  batch {i+1:>4d} / {n_batches}  "
                  f"({100*(i+1)/n_batches:5.1f}%)   "
                  f"elapsed = {time.perf_counter() - t_start:6.1f} s")

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_total = time.perf_counter() - t_start

    avg_per_batch = float(np.mean(per_batch_times))
    samples_per_sec = N / t_total

    print("\n" + "=" * 72)
    print(f" LRA pre-correction timing ({args.dataset})")
    print("=" * 72)
    print(f"  Samples:                       {N}")
    print(f"  Batch size:                    {bs}")
    print(f"  k (KNN):                       {args.k}")
    print(f"  Feature loading:               {t_load:.2f} s   (one-off)")
    print(f"  One full pre-correction pass:  {t_total:.2f} s   = {t_total/60:.2f} min")
    print(f"  Avg per batch:                 {avg_per_batch*1000:.1f} ms")
    print(f"  Throughput:                    {samples_per_sec:.0f} samples / s")
    print("=" * 72)

    out = {
        'method': 'LRA',
        'dataset': args.dataset,
        'n_samples': int(N),
        'batch_size': int(bs),
        'k_knn': int(args.k),
        'n_class': int(args.n_class),
        'feature_loading_s': float(t_load),
        'one_pass_total_s': float(t_total),
        'one_pass_total_min': float(t_total / 60),
        'avg_per_batch_ms': float(avg_per_batch * 1000),
        'samples_per_sec': float(samples_per_sec),
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] -> {args.output}")


if __name__ == '__main__':
    main()
