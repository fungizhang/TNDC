"""
R1.4 — Aggregate 5-seed runs (TNDC vs prototype-only baseline) and produce
summary tables with paired statistical tests.

For each (dataset, IDN ratio) configuration we report:
  - per-seed NDC subset accuracy and full-set accuracy for both TNDC and
    the prototype-only baseline (CIFAR-10 / CIFAR-100 only, since real
    datasets have no clean labels)
  - mean ± std across 5 seeds
  - paired Wilcoxon signed-rank test on (TNDC, baseline) per-seed pairs
  - paired t-test (Welch unnecessary since paired) as a parametric reference
  - 95% bootstrap CI of the mean Δ (NDC, full)

For real datasets (Clothing1M, mini-WebVision) we report TNDC's internal
stability: labels-changed mean ± CV across seeds.

Usage:
    python aggregate_R14.py
"""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict
from statistics import mean, pstdev, stdev


# ----------------------------------------------------------------------------
# Statistics helpers (avoid scipy dependency where reasonable)
# ----------------------------------------------------------------------------

def paired_t_test(diffs):
    """Two-sided paired t-test (vs zero) using Student's t. Returns
    (t_stat, df, p_value_two_sided). For n=5 this gives df=4."""
    n = len(diffs)
    if n < 2:
        return float('nan'), 0, float('nan')
    m = mean(diffs)
    s = stdev(diffs)  # sample std
    if s == 0:
        return float('inf') if m != 0 else 0.0, n - 1, 0.0
    t = m / (s / math.sqrt(n))
    df = n - 1
    # Use scipy if available for accurate p; otherwise fall back to a t-table
    try:
        from scipy import stats as sp_stats  # type: ignore
        p = 2 * (1 - sp_stats.t.cdf(abs(t), df))
        return float(t), df, float(p)
    except ImportError:
        # rough two-sided p from normal approx (only OK for df >= 10)
        # for df=4 we conservatively bound:
        # |t| > 2.776 => p < 0.05; |t| > 4.604 => p < 0.01; |t| > 8.610 => p < 0.001
        absT = abs(t)
        if absT > 8.610:
            return float(t), df, 0.001
        if absT > 4.604:
            return float(t), df, 0.01
        if absT > 2.776:
            return float(t), df, 0.05
        if absT > 2.132:
            return float(t), df, 0.10
        return float(t), df, 0.20  # not significant at common alphas


def wilcoxon_signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank test. For n=5 we use exact
    permutation when scipy is not available. Returns (W, p_value)."""
    n = len(diffs)
    if n == 0:
        return float('nan'), float('nan')
    try:
        from scipy import stats as sp_stats  # type: ignore
        # scipy: zero_method='wilcox' drops zeros; 'pratt' includes them
        res = sp_stats.wilcoxon(diffs, alternative='two-sided',
                                zero_method='wilcox')
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        # Manual exact test (small n)
        nonzero = [d for d in diffs if d != 0]
        m = len(nonzero)
        if m == 0:
            return 0.0, 1.0
        abs_ranks = sorted([(abs(d), 1 if d > 0 else -1) for d in nonzero],
                            key=lambda x: x[0])
        W_pos = sum((i + 1) for i, (_, s) in enumerate(abs_ranks) if s > 0)
        # Exact two-sided p: enumerate 2**m sign assignments
        from itertools import product
        ranks = list(range(1, m + 1))
        observed = W_pos
        total_more_extreme = 0
        for signs in product([0, 1], repeat=m):
            ws = sum(r for r, s in zip(ranks, signs) if s)
            T_mid = m * (m + 1) / 4
            if abs(ws - T_mid) >= abs(observed - T_mid):
                total_more_extreme += 1
        p = total_more_extreme / (2 ** m)
        return float(W_pos), float(p)


def bootstrap_ci(diffs, n_boot=10000, alpha=0.05, seed=0):
    """Percentile bootstrap CI of the mean."""
    if not diffs:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randint(0, n - 1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return lo, hi


# ----------------------------------------------------------------------------
# Evaluation utilities
# ----------------------------------------------------------------------------

def load_corrected(path):
    with open(path) as f:
        return json.load(f)


def reproduce_cifar_labels(dataset, mode, ratio, seed):
    """Re-run dataloader with the given seed to recover (clean, noisy) labels."""
    import numpy as np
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
    import numpy as np
    return (np.array(train.dataset.clean_label),
            np.array(train.dataset.noise_label))


def compute_ndc_set(clean_labels, noisy_labels, n_class):
    """Identify NDC classes per Definition 1, return (ndc_classes, ndc_sample_indices).

    A class c is NDC iff n_{c,c} < max_{k != c} n_{c,k},
    where n_{c,k} = #{i : noisy_i = c AND clean_i = k}
    (i.e., look at the *noisy* bucket c and count its true-label distribution).
    This matches identify_ndc_classes.py used by Table R1.1.
    """
    import numpy as np
    from collections import defaultdict

    n = len(noisy_labels)
    # n_{c,k} indexed by [noisy_class][clean_class]
    per_class_dist = {c: defaultdict(int) for c in range(n_class)}
    for noi, cle in zip(noisy_labels, clean_labels):
        per_class_dist[int(noi)][int(cle)] += 1

    ndc_classes = []
    for c in range(n_class):
        dist = per_class_dist[c]
        if not dist:
            continue
        n_cc = dist.get(c, 0)
        other = {k: v for k, v in dist.items() if k != c}
        if not other:
            continue
        max_other = max(other.values())
        if n_cc < max_other:
            ndc_classes.append(c)

    ndc_set = set(int(c) for c in ndc_classes)
    # NDC samples = indices whose NOISY label is in an NDC class
    ndc_idx = [i for i in range(n) if int(noisy_labels[i]) in ndc_set]
    return ndc_set, ndc_idx


def evaluate(corrected, clean, ndc_indices):
    import numpy as np
    corrected = np.asarray(corrected)
    full = float((corrected == clean).mean())
    if ndc_indices:
        idx = np.asarray(ndc_indices, dtype=int)
        ndc = float((corrected[idx] == clean[idx]).mean())
        non_idx = np.asarray([i for i in range(len(clean)) if i not in set(ndc_indices)],
                             dtype=int)
        non = float((corrected[non_idx] == clean[non_idx]).mean()) if len(non_idx) else 0.0
    else:
        ndc = 0.0
        non = full
    return full, ndc, non


# ----------------------------------------------------------------------------
# Per-dataset configurations
# ----------------------------------------------------------------------------

CIFAR_CFG = [
    {
        'name': 'CIFAR-10 IDN-0.6',
        'dataset': 'cifar10', 'mode': 'idn', 'ratio': 0.6, 'n_class': 10,
        'tag_tndc':     'R14_c10_tndc',
        'tag_baseline': 'R14_c10_baseline',
    },
    {
        'name': 'CIFAR-100 IDN-0.6',
        'dataset': 'cifar100', 'mode': 'idn', 'ratio': 0.6, 'n_class': 100,
        'tag_tndc':     'R14_c100_tndc',
        'tag_baseline': 'R14_c100_baseline',
    },
]

REAL_CFG = [
    {
        'name': 'Clothing1M (64K subset)',
        'dataset': 'clothing1m', 'mode': 'real', 'ratio': 0.0,
        'tag_tndc':     'R14_clothing1m_tndc',
        'tag_baseline': 'R14_clothing1m_baseline',
    },
    {
        'name': 'mini-WebVision',
        'dataset': 'webvision_mini', 'mode': 'real', 'ratio': 0.0,
        'tag_tndc':     'R14_webvision_tndc',
        'tag_baseline': 'R14_webvision_baseline',
    },
]

SEEDS = [7, 42, 123, 999, 2024]


def cifar_section(cfg, tndc_dir, results_dir):
    print()
    print("=" * 84)
    print(f"  {cfg['name']}  —  5-seed paired comparison")
    print("=" * 84)

    rows = []
    for seed in SEEDS:
        tndc_path = os.path.join(tndc_dir,
            f"dino_mod_labels_{cfg['dataset']}_{cfg['mode']}_{cfg['ratio']}_seed{seed}_{cfg['tag_tndc']}.json")
        base_path = os.path.join(tndc_dir,
            f"dino_mod_labels_{cfg['dataset']}_{cfg['mode']}_{cfg['ratio']}_seed{seed}_{cfg['tag_baseline']}.json")
        if not (os.path.isfile(tndc_path) and os.path.isfile(base_path)):
            print(f"  [skip] seed {seed}: missing file ({tndc_path} or baseline)")
            continue

        clean, noisy = reproduce_cifar_labels(
            cfg['dataset'], cfg['mode'], cfg['ratio'], seed
        )
        ndc_set, ndc_idx = compute_ndc_set(clean, noisy, cfg['n_class'])

        tndc_corr = load_corrected(tndc_path)
        base_corr = load_corrected(base_path)

        t_full, t_ndc, t_non = evaluate(tndc_corr, clean, ndc_idx)
        b_full, b_ndc, b_non = evaluate(base_corr, clean, ndc_idx)

        rows.append({
            'seed': seed,
            'n_ndc_classes': len(ndc_set),
            'n_ndc_samples': len(ndc_idx),
            't_full': t_full, 't_ndc': t_ndc, 't_non': t_non,
            'b_full': b_full, 'b_ndc': b_ndc, 'b_non': b_non,
        })

    if not rows:
        print("  no rows; skipping.")
        return

    # ---- per-seed table ----
    print()
    print(f" {'seed':>5}  {'#NDC cls':>9}  {'#NDC samp':>10}  "
          f"{'TNDC NDC':>9}  {'Base NDC':>9}  {'Δ NDC':>8}  "
          f"{'TNDC Full':>10}  {'Base Full':>10}  {'Δ Full':>8}")
    print(" " + "-" * 100)
    for r in rows:
        print(f" {r['seed']:>5}  {r['n_ndc_classes']:>9}  {r['n_ndc_samples']:>10}  "
              f"{100*r['t_ndc']:>8.2f}%  {100*r['b_ndc']:>8.2f}%  {100*(r['t_ndc']-r['b_ndc']):>+7.2f}  "
              f"{100*r['t_full']:>9.2f}%  {100*r['b_full']:>9.2f}%  {100*(r['t_full']-r['b_full']):>+7.2f}")

    # ---- stats ----
    diffs_ndc  = [(r['t_ndc']  - r['b_ndc'])  * 100 for r in rows]
    diffs_full = [(r['t_full'] - r['b_full']) * 100 for r in rows]
    tndc_ndc   = [r['t_ndc']  * 100 for r in rows]
    base_ndc   = [r['b_ndc']  * 100 for r in rows]
    tndc_full  = [r['t_full'] * 100 for r in rows]
    base_full  = [r['b_full'] * 100 for r in rows]

    print()
    print(f" {'Aggregate (n='+str(len(rows))+' seeds)':<35} {'TNDC':>16}  {'Baseline':>16}  {'Δ':>16}")
    print(" " + "-" * 100)
    print(f" {'NDC subset acc (%, mean ± std)':<35} "
          f"{mean(tndc_ndc):>9.2f} ± {stdev(tndc_ndc):>4.2f}  "
          f"{mean(base_ndc):>9.2f} ± {stdev(base_ndc):>4.2f}  "
          f"{mean(diffs_ndc):>+9.2f} ± {stdev(diffs_ndc):>4.2f}")
    print(f" {'Full acc (%, mean ± std)':<35} "
          f"{mean(tndc_full):>9.2f} ± {stdev(tndc_full):>4.2f}  "
          f"{mean(base_full):>9.2f} ± {stdev(base_full):>4.2f}  "
          f"{mean(diffs_full):>+9.2f} ± {stdev(diffs_full):>4.2f}")

    # paired tests on NDC
    t_stat, df, p_t = paired_t_test(diffs_ndc)
    W, p_w = wilcoxon_signed_rank(diffs_ndc)
    lo, hi = bootstrap_ci(diffs_ndc)
    print()
    print(f" Paired tests on Δ (NDC subset acc, TNDC − Baseline):")
    print(f"   mean Δ           : {mean(diffs_ndc):+.2f} pp  "
          f"(95% bootstrap CI: [{lo:+.2f}, {hi:+.2f}])")
    print(f"   paired t-test    : t({df}) = {t_stat:.3f},  p ≈ {p_t:.4f}")
    print(f"   Wilcoxon signed  : W = {W:.1f},  p ≈ {p_w:.4f}")

    # paired tests on full
    t_stat_f, df_f, p_t_f = paired_t_test(diffs_full)
    W_f, p_w_f = wilcoxon_signed_rank(diffs_full)
    lo_f, hi_f = bootstrap_ci(diffs_full)
    print()
    print(f" Paired tests on Δ (Full acc, TNDC − Baseline):")
    print(f"   mean Δ           : {mean(diffs_full):+.2f} pp  "
          f"(95% bootstrap CI: [{lo_f:+.2f}, {hi_f:+.2f}])")
    print(f"   paired t-test    : t({df_f}) = {t_stat_f:.3f},  p ≈ {p_t_f:.4f}")
    print(f"   Wilcoxon signed  : W = {W_f:.1f},  p ≈ {p_w_f:.4f}")

    # CSV
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir,
        f"R14_{cfg['dataset']}_{cfg['mode']}_{cfg['ratio']}.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'n_ndc_classes', 'n_ndc_samples',
                    'tndc_full', 'tndc_ndc', 'tndc_non',
                    'baseline_full', 'baseline_ndc', 'baseline_non',
                    'delta_ndc', 'delta_full'])
        for r in rows:
            w.writerow([r['seed'], r['n_ndc_classes'], r['n_ndc_samples'],
                        f"{100*r['t_full']:.4f}", f"{100*r['t_ndc']:.4f}",
                        f"{100*r['t_non']:.4f}",
                        f"{100*r['b_full']:.4f}", f"{100*r['b_ndc']:.4f}",
                        f"{100*r['b_non']:.4f}",
                        f"{100*(r['t_ndc']-r['b_ndc']):.4f}",
                        f"{100*(r['t_full']-r['b_full']):.4f}"])
    print(f"\n [save] {csv_path}")


def real_section(cfg, tndc_dir, results_dir):
    """Real datasets: no clean labels → only labels-changed stability."""
    print()
    print("=" * 84)
    print(f"  {cfg['name']}  —  5-seed internal stability (no clean labels)")
    print("=" * 84)

    # Each TNDC vs each baseline: count labels changed (corrected != noisy).
    # Note: we don't have noisy labels per seed at hand for clothing1m without
    # rerunning the dataloader; we count "labels changed" relative to a
    # reference baseline (each seed's *own* baseline output is the natural
    # comparison). What we report:
    #   - mean ± std of the corrected-label vector size matching across seeds
    #     (just to confirm same dataset).
    #   - TNDC vs baseline: count differing positions per seed.

    rows = []
    for seed in SEEDS:
        tndc_path = os.path.join(tndc_dir,
            f"dino_mod_labels_{cfg['dataset']}_{cfg['mode']}_{cfg['ratio']}_seed{seed}_{cfg['tag_tndc']}.json")
        base_path = os.path.join(tndc_dir,
            f"dino_mod_labels_{cfg['dataset']}_{cfg['mode']}_{cfg['ratio']}_seed{seed}_{cfg['tag_baseline']}.json")
        if not (os.path.isfile(tndc_path) and os.path.isfile(base_path)):
            print(f"  [skip] seed {seed}: missing file")
            continue
        tndc_corr = load_corrected(tndc_path)
        base_corr = load_corrected(base_path)
        n = len(tndc_corr)
        if len(base_corr) != n:
            print(f"  [skip] seed {seed}: length mismatch")
            continue
        diff = sum(1 for a, b in zip(tndc_corr, base_corr) if a != b)
        rows.append({'seed': seed, 'n': n,
                     'tndc_vs_base_diff': diff,
                     'pct_diff': 100 * diff / n})

    if not rows:
        print("  no rows; skipping.")
        return

    print()
    print(f" {'seed':>5}  {'samples':>9}  "
          f"{'TNDC↔Baseline differ (labels)':>32}  {'% of dataset':>14}")
    print(" " + "-" * 70)
    for r in rows:
        print(f" {r['seed']:>5}  {r['n']:>9}  "
              f"{r['tndc_vs_base_diff']:>32}  {r['pct_diff']:>13.2f}%")

    diffs = [r['pct_diff'] for r in rows]
    print()
    print(f" Mean across 5 seeds:  {mean(diffs):.2f} %")
    print(f" Std  across 5 seeds:  {stdev(diffs):.3f} pp   "
          f"(CV = {stdev(diffs)/mean(diffs)*100:.2f}%)")

    # CSV
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir,
        f"R14_{cfg['dataset']}_{cfg['mode']}_{cfg['ratio']}.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'n_samples',
                    'tndc_vs_baseline_differ', 'pct_differ'])
        for r in rows:
            w.writerow([r['seed'], r['n'], r['tndc_vs_base_diff'],
                        f"{r['pct_diff']:.4f}"])
    print(f"\n [save] {csv_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tndc_dir', default='./tndc_outputs')
    p.add_argument('--results_dir', default='./results')
    args = p.parse_args()

    for cfg in CIFAR_CFG:
        cifar_section(cfg, args.tndc_dir, args.results_dir)

    for cfg in REAL_CFG:
        real_section(cfg, args.tndc_dir, args.results_dir)

    print("\n" + "=" * 84)
    print(" DONE.")
    print("=" * 84)


if __name__ == '__main__':
    main()
