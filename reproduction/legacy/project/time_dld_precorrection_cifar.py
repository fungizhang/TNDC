"""
Time DLD's pre-correction pass on CIFAR-10 / CIFAR-100.

DLD's pre-correction is per-batch and per-epoch: precorrect_labels_in_two_view
is called inside the inner training loop. The cost of a single "pre-correction
pass" is therefore one full pass over the training set (≈ one epoch's worth
of pre-correction work).

For Table R4.1 we report ONE full pass = the cost paid once per epoch by DLD,
which is the natural counterpart to TNDC's one-off preprocessing cost.

Usage (CIFAR-10):
    python time_dld_precorrection_cifar.py \
        --dataset cifar10 \
        --feature_dir /mnt/zfj/dataset/cifar-10-batches-py/fp_embed_train_cifar \
        --batch_size 256 --k 50 --n_class 10

Usage (CIFAR-100):
    python time_dld_precorrection_cifar.py \
        --dataset cifar100 \
        --feature_dir /mnt/zfj/dataset/cifar-100-python/fp_embed_train_cifar \
        --batch_size 256 --k 50 --n_class 100

Output: stdout + JSON at results/timing_dld_{dataset}.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def add_dld_to_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, '..', '5_DLD', 'utils'),
        os.path.join(here, '5_DLD', 'utils'),
        '/mnt/zfj/projects/paper1/TNDC-main/5_DLD/utils',
    ]
    for c in candidates:
        if os.path.isdir(c):
            sys.path.insert(0, c)
            return c
    raise FileNotFoundError(
        "Could not locate 5_DLD/utils. Edit `add_dld_to_path` or run from "
        "the TNDC-main directory."
    )


def load_cifar_features(feature_dir, device):
    """Load DLD's pre-computed weak+strong CIFAR features.

    DLD stores them through prepare_2_fp_x as
        <train_embed_dir>_weak.pt and <train_embed_dir>_strong.pt
    (see prepare_2_fp_x in 5_DLD/utils/learning.py).
    We also accept .npy filenames in case the user re-extracted with the
    WebVision-style script.
    """
    candidates = [
        (feature_dir + '_weak.pt', feature_dir + '_strong.pt'),
        (feature_dir + '_weak.npy', feature_dir + '_strong.npy'),
        (os.path.join(feature_dir, 'fp_embed_train_weak.pt'),
         os.path.join(feature_dir, 'fp_embed_train_strong.pt')),
    ]
    for w, s in candidates:
        if os.path.exists(w) and os.path.exists(s):
            print(f"[load] weak:   {w}")
            print(f"[load] strong: {s}")
            if w.endswith('.npy'):
                weak = torch.tensor(np.load(w)).to(device)
                strong = torch.tensor(np.load(s)).to(device)
            else:
                weak = torch.load(w, map_location=device)
                strong = torch.load(s, map_location=device)
                if isinstance(weak, np.ndarray):
                    weak = torch.tensor(weak).to(device)
                if isinstance(strong, np.ndarray):
                    strong = torch.tensor(strong).to(device)
            return weak.float(), strong.float()
    raise FileNotFoundError(
        f"Could not find weak/strong CIFAR features under {feature_dir}. "
        f"Run DLD's prepare_2_fp_x to extract them first."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='cifar10',
                   choices=['cifar10', 'cifar100'])
    p.add_argument('--feature_dir', type=str, required=True,
                   help='Path used by DLD as `train_embed_dir`, i.e. without '
                        'the _weak/_strong suffix. e.g. '
                        '/mnt/zfj/dataset/cifar-10-batches-py/fp_embed_train_cifar')
    p.add_argument('--noisy_label_file', type=str, default=None,
                   help='Optional path to noisy label JSON. If omitted we '
                        'fabricate dummy labels (the timing does not depend '
                        'on label values).')
    p.add_argument('--n_class', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=256,
                   help="Match DLD's training batch size.")
    p.add_argument('--k', type=int, default=50)
    p.add_argument('--use_cosine_similarity', action='store_true', default=True)
    p.add_argument('--to_single_label', action='store_true', default=True)
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--n_warmup_batches', type=int, default=3)
    p.add_argument('--output', type=str, default=None,
                   help='Output JSON path. Default results/timing_dld_{dataset}.json')
    args = p.parse_args()

    if args.output is None:
        args.output = f'results/timing_dld_{args.dataset}.json'

    dld_utils_dir = add_dld_to_path()
    print(f"[setup] DLD utils: {dld_utils_dir}")
    print(f"[setup] device:    {args.device}")
    from pre_correction import precorrect_labels_in_two_view

    device = torch.device(args.device)

    # ----- feature loading -----
    t0 = time.perf_counter()
    weak_embed, strong_embed = load_cifar_features(args.feature_dir, device)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_load = time.perf_counter() - t0
    N = weak_embed.shape[0]
    print(f"[load] features: weak={tuple(weak_embed.shape)}, "
          f"strong={tuple(strong_embed.shape)}")
    print(f"[load] feature loading: {t_load:.2f} s")

    # ----- noisy labels -----
    if args.noisy_label_file and os.path.exists(args.noisy_label_file):
        with open(args.noisy_label_file) as f:
            noisy_labels = torch.tensor(json.load(f), dtype=torch.long).to(device)
        print(f"[load] noisy labels: {args.noisy_label_file} "
              f"({noisy_labels.shape[0]} samples)")
    else:
        # Timing is insensitive to label values; use uniform random labels.
        rng = np.random.default_rng(42)
        noisy_labels = torch.tensor(
            rng.integers(0, args.n_class, size=N), dtype=torch.long
        ).to(device)
        print(f"[load] noisy labels: random fallback (timing only)")

    # ----- one full pre-correction pass -----
    indices = torch.arange(N, device=device)
    bs = args.batch_size
    n_batches = (N + bs - 1) // bs

    print(f"\n[warmup] {args.n_warmup_batches} batches ...")
    for i in range(min(args.n_warmup_batches, n_batches)):
        s = i * bs
        e = min(s + bs, N)
        b = indices[s:e]
        _ = precorrect_labels_in_two_view(
            fp_embd_w=weak_embed[b], fp_embd_s=strong_embed[b],
            y_noisy=noisy_labels[b],
            weak_embed=weak_embed, strong_embed=strong_embed,
            noisy_labels=noisy_labels,
            k=args.k, n_class=args.n_class,
            use_cosine_similarity=args.use_cosine_similarity,
            to_single_label=args.to_single_label,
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
        _ = precorrect_labels_in_two_view(
            fp_embd_w=weak_embed[b], fp_embd_s=strong_embed[b],
            y_noisy=noisy_labels[b],
            weak_embed=weak_embed, strong_embed=strong_embed,
            noisy_labels=noisy_labels,
            k=args.k, n_class=args.n_class,
            use_cosine_similarity=args.use_cosine_similarity,
            to_single_label=args.to_single_label,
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
    print(f" DLD pre-correction timing ({args.dataset})")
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
        'method': 'DLD',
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
