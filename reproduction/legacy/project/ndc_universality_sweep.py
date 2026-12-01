"""
R1.5 — NDC universality sweep.

For each (dataset, noise_mode, noise_ratio) configuration, reproduce the
noisy labels using the same dataloader+seed as the TNDC main paper, and
count how many classes satisfy Definition 1 (Noise-Dominant Class). This
script does NOT run the TNDC pipeline; it only computes the NDC statistics.

Configurations swept:
    dataset    : {cifar10, cifar100}
    noise_mode : {sym, asym, idn}
    noise_ratio: {0.2, 0.4, 0.6, 0.8}
    seed       : 42 (default)

Total: 2 × 3 × 4 = 24 configurations. Each takes ~30 seconds (mostly
dataloader cost), so the full sweep runs in well under 15 minutes.

Output:
    results/R15_ndc_universality.csv
    stdout summary table

Usage:
    python ndc_universality_sweep.py
"""

import argparse
import csv
import os
import random
import sys

import numpy as np


def reproduce_labels(dataset, mode, ratio, seed):
    """Return (clean, noisy) numpy arrays with the same noise injection
    that TNDC's main run sees."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    from dataloader import dataloader_cifar as dataloader
    path_map = {
        'cifar10':  '/mnt/zfj/dataset/cifar-10-batches-py',
        'cifar100': '/mnt/zfj/dataset/cifar-100-python',
    }
    loader = dataloader.cifar_dataloader(
        dataset, noise_mode=mode, noise_ratio=ratio,
        batch_size=64, num_workers=4,
        root_dir=path_map[dataset], model='dino',
    )
    train = loader.run('train')
    clean = np.array(train.dataset.clean_label)
    noisy = np.array(train.dataset.noise_label)
    return clean, noisy


def compute_ndc_classes(clean, noisy, n_class):
    """Definition 1: class c is NDC iff n_{c,c} < max_{k != c} n_{c,k}
    (more samples of true class c get mislabeled to some k than stay c).
    """
    ndc_classes = []
    n_cc_list = []
    max_other_list = []
    for c in range(n_class):
        mask = clean == c
        if mask.sum() == 0:
            continue
        noisy_in_c = noisy[mask]
        n_cc = int((noisy_in_c == c).sum())
        other_counts = [int((noisy_in_c == k).sum())
                        for k in range(n_class) if k != c]
        max_other = max(other_counts) if other_counts else 0
        n_cc_list.append(n_cc)
        max_other_list.append(max_other)
        if n_cc < max_other:
            ndc_classes.append(c)
    return ndc_classes, n_cc_list, max_other_list


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--results_dir', default='./results')
    p.add_argument('--datasets', nargs='+', default=['cifar10', 'cifar100'])
    p.add_argument('--noise_modes', nargs='+', default=['sym', 'asym', 'idn'])
    p.add_argument('--noise_ratios', nargs='+', type=float,
                   default=[0.2, 0.4, 0.6, 0.8])
    args = p.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    n_class_map = {'cifar10': 10, 'cifar100': 100}
    rows = []
    print("=" * 92)
    print(f" R1.5  NDC universality sweep   (seed = {args.seed})")
    print("=" * 92)
    print(f" {'dataset':<10} {'mode':<6} {'ratio':>6}  "
          f"{'#NDC cls':>9}  {'NDC frac':>9}  "
          f"{'NDC samples':>12}  {'NDC coverage':>13}  "
          f"{'raw_noisy_acc':>13}")
    print("-" * 92)

    for ds in args.datasets:
        n_class = n_class_map[ds]
        for mode in args.noise_modes:
            for r in args.noise_ratios:
                try:
                    clean, noisy = reproduce_labels(ds, mode, r, args.seed)
                except Exception as e:
                    print(f" {ds:<10} {mode:<6} {r:>6.2f}  "
                          f"FAILED ({e!r})")
                    continue
                ndc_classes, _, _ = compute_ndc_classes(clean, noisy, n_class)
                n_ndc = len(ndc_classes)
                ndc_frac = n_ndc / n_class
                ndc_set = set(int(c) for c in ndc_classes)
                ndc_sample_mask = np.array(
                    [bool(int(x) in ndc_set) for x in noisy]
                )
                n_ndc_samples = int(ndc_sample_mask.sum())
                ndc_coverage = n_ndc_samples / len(clean)
                raw_acc = float((noisy == clean).mean())

                rows.append({
                    'dataset':      ds,
                    'noise_mode':   mode,
                    'noise_ratio':  r,
                    'n_total_classes': n_class,
                    'n_ndc_classes':   n_ndc,
                    'ndc_class_frac':  ndc_frac,
                    'n_ndc_samples':   n_ndc_samples,
                    'ndc_coverage':    ndc_coverage,
                    'raw_noisy_acc':   raw_acc,
                    'ndc_classes':     ndc_classes,
                })
                print(f" {ds:<10} {mode:<6} {r:>6.2f}  "
                      f"{n_ndc:>3d}/{n_class:<3d}    "
                      f"{100*ndc_frac:>7.1f}%   "
                      f"{n_ndc_samples:>10d} / {len(clean)}  "
                      f"{100*ndc_coverage:>11.1f}%   "
                      f"{100*raw_acc:>11.2f}%")

    print("=" * 92)

    # CSV
    csv_path = os.path.join(args.results_dir, "R15_ndc_universality.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'noise_mode', 'noise_ratio',
                    'n_total_classes', 'n_ndc_classes', 'ndc_class_frac',
                    'n_ndc_samples', 'ndc_coverage', 'raw_noisy_acc'])
        for r in rows:
            w.writerow([
                r['dataset'], r['noise_mode'], r['noise_ratio'],
                r['n_total_classes'], r['n_ndc_classes'],
                f"{r['ndc_class_frac']:.4f}",
                r['n_ndc_samples'], f"{r['ndc_coverage']:.4f}",
                f"{r['raw_noisy_acc']:.4f}",
            ])
    print(f"\n[save] {csv_path}")


if __name__ == '__main__':
    main()
