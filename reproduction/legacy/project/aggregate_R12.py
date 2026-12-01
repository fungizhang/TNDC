"""
R1.2: NDC coverage vs TNDC gain analysis.

For each (dataset, noise_mode, ratio) configuration in the synthetic-noise
benchmarks, this script computes:
    1. NDC coverage  = |samples whose noisy label is in an NDC class| / N_total
    2. TNDC gain     = (DLD + TNDC) accuracy − DLD baseline accuracy
and reports the Pearson correlation between the two, plus a scatter plot.

The TNDC gains are read from a hard-coded table populated from the main
results in the paper (Fig. 6 / 7). NDC coverage is computed by reading the
pre-computed NDC subset JSON files produced by identify_ndc_classes.py.

Outputs:
    results/table_R1_2.txt     human-readable table for the rebuttal
    results/table_R1_2.csv     machine-readable
    results/figure_R1_2.pdf    scatter plot (NDC coverage vs TNDC gain)
    results/figure_R1_2.png    same plot in PNG

Usage:
    python aggregate_R12.py
"""

import argparse
import csv
import json
import os
import sys

import numpy as np


# =============================================================================
# Hard-coded TNDC gains from the paper's Fig. 6 / 7
# =============================================================================
# (dataset, noise_mode, ratio) -> (DLD baseline acc %, DLD+TNDC acc %)
MAIN_TABLE = {
    ('cifar10',  'idn', 0.2): (97.0, 97.2),
    ('cifar10',  'idn', 0.4): (96.8, 97.3),
    ('cifar10',  'idn', 0.6): (44.5, 96.3),
    ('cifar10',  'idn', 0.8): ( 3.3, 95.0),
    ('cifar100', 'idn', 0.2): (81.2, 84.5),
    ('cifar100', 'idn', 0.4): (80.9, 84.2),
    ('cifar100', 'idn', 0.6): (56.0, 83.7),
    ('cifar100', 'idn', 0.8): ( 4.9, 81.7),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ndc_dir', type=str, default='results',
                   help='Directory with ndc_classes_<dataset>_<noise>_<ratio>_seed42.json')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output_dir', type=str, default='results')
    p.add_argument('--ratios', nargs='+', type=float,
                   default=[0.4, 0.6, 0.8],
                   help='Noise ratios to include (the paper reports more, but '
                        'R1.2 focuses on these three where NDC is non-trivial).')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    for dataset in ['cifar10', 'cifar100']:
        for ratio in args.ratios:
            key = (dataset, 'idn', ratio)
            if key not in MAIN_TABLE:
                print(f"[skip] {key} not in MAIN_TABLE")
                continue
            dld_acc, tndc_acc = MAIN_TABLE[key]
            gain = tndc_acc - dld_acc

            ndc_path = os.path.join(
                args.ndc_dir,
                f"ndc_classes_{dataset}_idn_{ratio}_seed{args.seed}.json"
            )
            if not os.path.isfile(ndc_path):
                print(f"[!!] missing NDC file: {ndc_path}")
                print(f"    Run identify_ndc_classes.py for {dataset} IDN {ratio} first.")
                continue
            with open(ndc_path) as f:
                ndc = json.load(f)
            coverage = ndc['ndc_subset_size'] / ndc['total_samples']
            n_ndc = ndc['num_ndc_classes']
            total_classes = ndc['num_total_classes']

            rows.append({
                'dataset': dataset,
                'ratio': ratio,
                'n_ndc_classes': n_ndc,
                'total_classes': total_classes,
                'ndc_subset_size': ndc['ndc_subset_size'],
                'total_samples': ndc['total_samples'],
                'coverage': coverage,
                'dld_acc': dld_acc,
                'tndc_acc': tndc_acc,
                'gain': gain,
            })

    if len(rows) < 2:
        print(f"[!!] Only {len(rows)} configurations available — need at least 2 for correlation.")
        sys.exit(1)

    # --- Pearson correlation ---
    coverages = np.array([r['coverage'] for r in rows])
    gains     = np.array([r['gain']     for r in rows])

    # Pearson
    cov_z = (coverages - coverages.mean()) / (coverages.std() + 1e-12)
    gain_z = (gains - gains.mean()) / (gains.std() + 1e-12)
    rho = float(np.mean(cov_z * gain_z))

    # 2-tailed p-value via Fisher z-transform (approx; for n=6 it's only rough)
    n = len(rows)
    if n > 3 and abs(rho) < 1:
        z = 0.5 * np.log((1 + rho) / (1 - rho))
        se = 1.0 / np.sqrt(n - 3)
        from math import erf, sqrt
        p_value = 2 * (1 - 0.5 * (1 + erf(abs(z / se) / sqrt(2))))
    else:
        p_value = float('nan')

    # Spearman (rank correlation, more robust to outliers)
    cov_rank = np.argsort(np.argsort(coverages))
    gain_rank = np.argsort(np.argsort(gains))
    cov_rz = (cov_rank - cov_rank.mean()) / (cov_rank.std() + 1e-12)
    gain_rz = (gain_rank - gain_rank.mean()) / (gain_rank.std() + 1e-12)
    rho_spearman = float(np.mean(cov_rz * gain_rz))

    # --- Write text table ---
    txt_path = os.path.join(args.output_dir, 'table_R1_2.txt')
    with open(txt_path, 'w') as fh:
        def write(s=""):
            print(s)
            fh.write(s + '\n')

        write("=" * 92)
        write(" Table R1.2 — NDC coverage vs TNDC gain (synthetic-noise benchmarks)")
        write("=" * 92)
        write("")
        header = (f" {'Dataset':<10} {'Ratio':>6} {'#NDC':>7} "
                 f"{'NDC subset':>12} {'Coverage':>10} "
                 f"{'DLD':>7} {'+TNDC':>8} {'Gain (pp)':>10}")
        write(header)
        write("-" * 92)
        for r in rows:
            write(f" {r['dataset']:<10} "
                  f"{r['ratio']:>6.1f} "
                  f"{r['n_ndc_classes']:>3d}/{r['total_classes']:<3d} "
                  f"{r['ndc_subset_size']:>6d}/{r['total_samples']:>5d} "
                  f"{r['coverage']*100:>9.2f}% "
                  f"{r['dld_acc']:>6.1f}% "
                  f"{r['tndc_acc']:>7.1f}% "
                  f"{r['gain']:>+9.2f}")
        write("-" * 92)
        write("")
        write(f" Pearson  ρ (coverage, gain) = {rho:+.4f}   "
              f"(p = {p_value:.4f}, n = {n})")
        write(f" Spearman ρ (coverage, gain) = {rho_spearman:+.4f}")
        write("")
        if abs(rho) > 0.7:
            write(f" → Strong positive correlation: TNDC gain scales with NDC prevalence.")
            write(f"   Supports R1.2 claim that TNDC's improvement targets the NDC regime.")
        elif abs(rho) > 0.4:
            write(f" → Moderate correlation: NDC coverage is one of several factors driving the gain.")
        else:
            write(f" → Weak correlation: TNDC gain is not strongly explained by NDC coverage.")
            write(f"   Consider rephrasing R1.2.")

    # --- Write CSV ---
    csv_path = os.path.join(args.output_dir, 'table_R1_2.csv')
    with open(csv_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'noise_mode', 'ratio',
                    'n_ndc_classes', 'total_classes',
                    'ndc_subset_size', 'total_samples',
                    'coverage', 'dld_acc', 'tndc_acc', 'gain_pp'])
        for r in rows:
            w.writerow([r['dataset'], 'idn', r['ratio'],
                        r['n_ndc_classes'], r['total_classes'],
                        r['ndc_subset_size'], r['total_samples'],
                        f"{r['coverage']:.6f}",
                        f"{r['dld_acc']:.2f}", f"{r['tndc_acc']:.2f}",
                        f"{r['gain']:.2f}"])

    # --- Scatter plot ---
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!!] matplotlib not available — skipping figure.")
        plt = None

    if plt is not None:
        fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=150)

        markers = {'cifar10': 'o', 'cifar100': 's'}
        colors  = {0.4: '#1f77b4', 0.6: '#ff7f0e', 0.8: '#d62728'}
        seen_dataset = set()
        seen_ratio = set()

        for r in rows:
            ds = r['dataset']
            ra = r['ratio']
            ax.scatter(r['coverage']*100, r['gain'],
                       marker=markers[ds], s=110,
                       facecolor=colors[ra], edgecolor='black',
                       linewidth=0.8, alpha=0.9,
                       label=None)
            # annotate
            ax.annotate(f"{ds[5:]}-{int(ra*100)}%",
                        (r['coverage']*100, r['gain']),
                        xytext=(7, -2), textcoords='offset points',
                        fontsize=8, color='#404040')

        # Linear fit
        x = np.array([r['coverage']*100 for r in rows])
        y = np.array([r['gain'] for r in rows])
        if len(x) >= 2 and x.std() > 0:
            m, b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, m*xs + b, '--', color='gray', linewidth=1, alpha=0.6,
                    label=f'linear fit (ρ = {rho:+.3f})')

        ax.set_xlabel('NDC coverage (% of training samples)', fontsize=11)
        ax.set_ylabel('TNDC gain over DLD (percentage points)', fontsize=11)
        ax.set_title('Fig. R1.2  TNDC gain vs NDC prevalence', fontsize=11.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)

        # Add separate legend for marker shapes (datasets)
        from matplotlib.lines import Line2D
        marker_legend = [
            Line2D([0], [0], marker='o', linestyle='None',
                   markerfacecolor='lightgray', markeredgecolor='black',
                   markersize=8, label='CIFAR-10'),
            Line2D([0], [0], marker='s', linestyle='None',
                   markerfacecolor='lightgray', markeredgecolor='black',
                   markersize=8, label='CIFAR-100'),
        ]
        leg2 = ax.legend(handles=marker_legend, loc='lower right',
                         fontsize=9, framealpha=0.9, title='dataset')
        ax.add_artist(leg2)
        # Restore the linear-fit legend
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)

        fig.tight_layout()
        fig_pdf = os.path.join(args.output_dir, 'figure_R1_2.pdf')
        fig_png = os.path.join(args.output_dir, 'figure_R1_2.png')
        fig.savefig(fig_pdf, bbox_inches='tight')
        fig.savefig(fig_png, bbox_inches='tight', dpi=200)
        plt.close(fig)

        print(f"\n[save] {fig_pdf}")
        print(f"[save] {fig_png}")

    print(f"[save] {txt_path}")
    print(f"[save] {csv_path}")


if __name__ == '__main__':
    main()
