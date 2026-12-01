"""
Time the DLD pre-correction pass on mini-WebVision.

DLD's pre-correction is *per-batch and per-epoch*: the precorrect_labels_in_two_view
function is called inside the inner training loop, so its cost is multiplied by the
number of training epochs. This script measures the cost of ONE complete pass over
the full training set (i.e. the cost incurred each epoch).

Components measured separately:
  - feature loading (weak + strong .npy files)
  - one full per-epoch pre-correction pass (batched at the same batch_size used by
    train_on_WebVision.py)

Usage:
    python time_dld_precorrection.py \
        --data_dir /mnt/zfj/dataset/others \
        --batch_size 64 \
        --k 50 --n_class 50

Output: stdout summary + JSON file at results/timing_dld_webvision.json.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def add_dld_to_path():
    """Locate 5_DLD/utils so that we can import precorrect_labels_in_two_view."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, '5_DLD', 'utils'),
        os.path.join(here, '..', '5_DLD', 'utils'),
        '/mnt/zfj/projects/paper1/TNDC-main/5_DLD/utils',
    ]
    for c in candidates:
        if os.path.isdir(c):
            sys.path.insert(0, c)
            return c
    raise FileNotFoundError(
        "Could not locate 5_DLD/utils. Edit `add_dld_to_path` or run from the "
        "TNDC-main directory."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, default='/mnt/zfj/dataset/others')
    p.add_argument('--batch_size', type=int, default=64,
                   help='Same as DLD train_on_WebVision.py default.')
    p.add_argument('--k', type=int, default=50,
                   help='KNN neighbour count used inside pre-correction.')
    p.add_argument('--n_class', type=int, default=50)
    p.add_argument('--use_cosine_similarity', action='store_true', default=True)
    p.add_argument('--to_single_label', action='store_true', default=True)
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--n_warmup_batches', type=int, default=2,
                   help='Warm-up batches before timing (CUDA kernel JIT, cuBLAS init).')
    p.add_argument('--output', type=str, default='results/timing_dld_webvision.json')
    args = p.parse_args()

    dld_utils_dir = add_dld_to_path()
    print(f"[setup] DLD utils path: {dld_utils_dir}")
    print(f"[setup] device: {args.device}")
    from pre_correction import precorrect_labels_in_two_view

    device = torch.device(args.device)

    # ----- 1. feature loading -----
    weak_path   = os.path.join(args.data_dir, 'fp_embed_train_webvision_weak.npy')
    strong_path = os.path.join(args.data_dir, 'fp_embed_train_webvision_strong.npy')
    labels_path = os.path.join(args.data_dir, 'train_labels_webvision.npy')

    for f in (weak_path, strong_path, labels_path):
        if not os.path.exists(f):
            print(f"[!!] missing: {f}")
            sys.exit(1)

    print(f"\n[load] weak features:   {weak_path}")
    print(f"[load] strong features: {strong_path}")
    print(f"[load] labels:          {labels_path}")

    t0 = time.perf_counter()
    weak_embed   = torch.tensor(np.load(weak_path)).to(device)
    strong_embed = torch.tensor(np.load(strong_path)).to(device)
    train_labels = torch.tensor(np.load(labels_path)).to(device).to(torch.long)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_load = time.perf_counter() - t0

    N = weak_embed.shape[0]
    print(f"[load] weak shape:   {tuple(weak_embed.shape)}")
    print(f"[load] strong shape: {tuple(strong_embed.shape)}")
    print(f"[load] labels:       {N} samples, {train_labels.max().item()+1} classes (max+1)")
    print(f"[load] feature loading: {t_load:.2f} s")

    # ----- 2. one full pre-correction pass over the entire training set -----
    indices = torch.arange(N, device=device)
    bs = args.batch_size
    n_batches = (N + bs - 1) // bs

    # warm-up
    print(f"\n[warmup] {args.n_warmup_batches} batches ...")
    for i in range(min(args.n_warmup_batches, n_batches)):
        s = i * bs
        e = min(s + bs, N)
        b = indices[s:e]
        _ = precorrect_labels_in_two_view(
            fp_embd_w=weak_embed[b], fp_embd_s=strong_embed[b],
            y_noisy=train_labels[b],
            weak_embed=weak_embed, strong_embed=strong_embed,
            noisy_labels=train_labels,
            k=args.k, n_class=args.n_class,
            use_cosine_similarity=args.use_cosine_similarity,
            to_single_label=args.to_single_label,
        )
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # actual timing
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
        _ = precorrect_labels_in_two_view(
            fp_embd_w=weak_embed[b], fp_embd_s=strong_embed[b],
            y_noisy=train_labels[b],
            weak_embed=weak_embed, strong_embed=strong_embed,
            noisy_labels=train_labels,
            k=args.k, n_class=args.n_class,
            use_cosine_similarity=args.use_cosine_similarity,
            to_single_label=args.to_single_label,
        )
        if device.type == 'cuda':
            torch.cuda.synchronize()
        per_batch_times.append(time.perf_counter() - tb0)

        if (i + 1) % max(1, n_batches // 10) == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  batch {i+1:>4d} / {n_batches}  "
                  f"({100*(i+1)/n_batches:5.1f}%)   "
                  f"elapsed = {elapsed:6.1f} s")

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_total = time.perf_counter() - t_start

    # ----- 3. summary -----
    avg_per_batch = float(np.mean(per_batch_times))
    samples_per_sec = N / t_total

    print("\n" + "=" * 72)
    print(" DLD pre-correction timing (mini-WebVision)")
    print("=" * 72)
    print(f"  Samples:                     {N}")
    print(f"  Batch size:                  {bs}")
    print(f"  k (KNN):                     {args.k}")
    print(f"  Feature loading:             {t_load:.2f} s   (one-off)")
    print(f"  One full pre-correction pass: {t_total:.2f} s   = {t_total/60:.2f} min")
    print(f"  Avg per batch:               {avg_per_batch*1000:.1f} ms")
    print(f"  Throughput:                  {samples_per_sec:.0f} samples / s")
    print()
    print(" Note: DLD's precorrect_labels_in_two_view is invoked inside the inner")
    print(" training loop, so this cost is incurred ONCE PER EPOCH. With DLD's")
    print(" default 80-epoch training schedule, the total pre-correction cost is")
    print(f" approximately 80 × {t_total:.0f} s = {80 * t_total:.0f} s "
          f"({80 * t_total / 60:.1f} min) over the full training run.")
    print("=" * 72)

    out = {
        'dataset': 'mini-WebVision',
        'n_samples': int(N),
        'batch_size': int(bs),
        'k_knn': int(args.k),
        'n_class': int(args.n_class),
        'feature_loading_s': float(t_load),
        'one_pass_total_s': float(t_total),
        'one_pass_total_min': float(t_total / 60),
        'avg_per_batch_ms': float(avg_per_batch * 1000),
        'samples_per_sec': float(samples_per_sec),
        'projected_80epoch_total_s': float(80 * t_total),
        'projected_80epoch_total_min': float(80 * t_total / 60),
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] -> {args.output}")


if __name__ == '__main__':
    main()
