"""
R4.2 — Aggregate sensitivity-sweep results and produce summary tables / plots.

Reads the 11 corrected-label JSON files produced by run_exp_R42.sh, evaluates
each on the full set and on the NDC subset (using the existing
results/ndc_classes_cifar100_idn_0.6_seed42.json), and outputs:

  results/table_R4_2a.txt  / .csv     (N sensitivity, τ=0.4)
  results/table_R4_2b.txt  / .csv     (τ sensitivity, N=5)
  results/figure_R4_2.pdf  / .png      (side-by-side line plots)

Usage:
    python aggregate_R42.py

The default file paths assume run_exp_R42.sh's defaults (CIFAR-100 IDN-0.6,
seed 42).
"""

import argparse
import csv
import json
import os
import random
import sys

import numpy as np


def load_clean_and_noisy(dataset, mode, ratio, seed):
    """Reproduce clean and noisy labels (same seed as TNDC pipeline)."""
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
    train_loader = loader.run('train')
    return (np.array(train_loader.dataset.clean_label),
            np.array(train_loader.dataset.noise_label))


def evaluate_one(json_path, clean, ndc_set):
    """Return (full_acc, ndc_acc, non_ndc_acc) in [0, 1]."""
    with open(json_path) as f:
        corrected = np.asarray(json.load(f))
    if len(corrected) != len(clean):
        raise ValueError(f"Length mismatch: {json_path}: "
                         f"{len(corrected)} vs {len(clean)}")
    full_acc = float((corrected == clean).mean())
    ndc_idx = np.array(sorted(ndc_set), dtype=int)
    ndc_acc = float((corrected[ndc_idx] == clean[ndc_idx]).mean()) if len(ndc_idx) else 0.0
    non_ndc_idx = np.array([i for i in range(len(clean)) if i not in ndc_set],
                           dtype=int)
    non_ndc_acc = float((corrected[non_ndc_idx] == clean[non_ndc_idx]).mean()) \
                  if len(non_ndc_idx) else 0.0
    return full_acc, ndc_acc, non_ndc_acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='cifar100')
    p.add_argument('--mode',    default='idn')
    p.add_argument('--ratio',   type=float, default=0.6)
    p.add_argument('--seed',    type=int, default=42)
    p.add_argument('--ndc_file', default=None,
                   help='Default: results/ndc_classes_<ds>_<mode>_<ratio>_seed<seed>.json')
    p.add_argument('--tndc_dir', default='./tndc_outputs')
    p.add_argument('--results_dir', default='./results')
    args = p.parse_args()

    if args.ndc_file is None:
        args.ndc_file = os.path.join(
            args.results_dir,
            f"ndc_classes_{args.dataset}_{args.mode}_{args.ratio}_seed{args.seed}.json"
        )

    os.makedirs(args.results_dir, exist_ok=True)

    # --- Load NDC subset info ---
    if not os.path.isfile(args.ndc_file):
        print(f"[!!] NDC file not found: {args.ndc_file}")
        print("    Run identify_ndc_classes.py first.")
        sys.exit(1)
    with open(args.ndc_file) as f:
        ndc_info = json.load(f)
    ndc_set = set(ndc_info['ndc_subset_indices'])
    print(f"[ndc] {ndc_info['num_ndc_classes']}/{ndc_info['num_total_classes']} "
          f"NDC classes, {len(ndc_set)} samples "
          f"({100*len(ndc_set)/ndc_info['total_samples']:.1f}% of total)")

    # --- Load clean and noisy labels ---
    clean, noisy = load_clean_and_noisy(
        args.dataset, args.mode, args.ratio, args.seed
    )
    print(f"[load] {len(clean)} samples loaded\n")

    # --- File paths ---
    base_prefix = (f"{args.tndc_dir}/dino_mod_labels_"
                   f"{args.dataset}_{args.mode}_{args.ratio}_seed{args.seed}_")
    default_path = base_prefix + "R42_default_N5_tau0.4.json"

    # ------ R4.2a: vary N ------
    n_values = [1, 3, 5, 7, 10]
    rows_n = []
    print("=" * 80)
    print(" R4.2a  Sensitivity to N (τ = 0.4)")
    print("=" * 80)
    for n in n_values:
        path = default_path if n == 5 else f"{base_prefix}R42a_N{n}.json"
        if not os.path.isfile(path):
            print(f"  [missing] N={n}: {path}")
            continue
        full, ndc, non_ndc = evaluate_one(path, clean, ndc_set)
        rows_n.append({'N': n, 'tau': 0.4,
                       'full_acc': full, 'ndc_acc': ndc, 'non_ndc_acc': non_ndc})
        print(f"  N={n:>2d}  full={full*100:6.2f}%  "
              f"NDC={ndc*100:6.2f}%  non-NDC={non_ndc*100:6.2f}%")

    # ------ R4.2b: vary τ ------
    tau_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rows_tau = []
    print("\n" + "=" * 80)
    print(" R4.2b  Sensitivity to τ (N = 5)")
    print("=" * 80)
    for tau in tau_values:
        path = default_path if tau == 0.4 else f"{base_prefix}R42b_tau{tau}.json"
        if not os.path.isfile(path):
            print(f"  [missing] τ={tau}: {path}")
            continue
        full, ndc, non_ndc = evaluate_one(path, clean, ndc_set)
        rows_tau.append({'N': 5, 'tau': tau,
                         'full_acc': full, 'ndc_acc': ndc,
                         'non_ndc_acc': non_ndc})
        print(f"  τ={tau:.2f}  full={full*100:6.2f}%  "
              f"NDC={ndc*100:6.2f}%  non-NDC={non_ndc*100:6.2f}%")

    # ------ Write text + CSV tables ------
    def write_table(rows, name, sweep_var, fixed_var_str):
        txt = os.path.join(args.results_dir, f"table_{name}.txt")
        csvf = os.path.join(args.results_dir, f"table_{name}.csv")
        with open(txt, 'w') as f:
            f.write(f" Table {name}  ({fixed_var_str})\n")
            f.write(" " + "-" * 60 + "\n")
            f.write(f" {sweep_var:>5}   {'Full acc':>9}  {'NDC acc':>9}  "
                    f"{'Non-NDC acc':>13}\n")
            f.write(" " + "-" * 60 + "\n")
            for r in rows:
                v = r[sweep_var]
                vstr = f"{v}" if isinstance(v, int) else f"{v:.2f}"
                f.write(f" {vstr:>5}   {r['full_acc']*100:>8.2f}%  "
                        f"{r['ndc_acc']*100:>8.2f}%  "
                        f"{r['non_ndc_acc']*100:>12.2f}%\n")
            f.write(" " + "-" * 60 + "\n")
        with open(csvf, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['N', 'tau', 'full_acc', 'ndc_acc', 'non_ndc_acc'])
            for r in rows:
                w.writerow([r['N'], r['tau'],
                            f"{r['full_acc']*100:.2f}",
                            f"{r['ndc_acc']*100:.2f}",
                            f"{r['non_ndc_acc']*100:.2f}"])
        print(f"\n[save] -> {txt}")
        print(f"[save] -> {csvf}")

    write_table(rows_n,   "R4_2a", "N",   "τ = 0.4 (default)")
    write_table(rows_tau, "R4_2b", "tau", "N = 5 (default)")

    # ------ Plot two separate line charts ------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm

        # ==========================================
        # 1. 全局字体与样式设置
        # ==========================================
        available_fonts = {f.name for f in fm.fontManager.ttflist}
        if 'Times New Roman' in available_fonts:
            plt.rcParams["font.family"] = ["Times New Roman", "serif"]
        else:
            plt.rcParams["font.family"] = ["DejaVu Serif", "serif"]

        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.labelsize'] = 13
        plt.rcParams['xtick.labelsize'] = 11
        plt.rcParams['ytick.labelsize'] = 11
        plt.rcParams['legend.fontsize'] = 12

    except ImportError:
        print("[!!] matplotlib not available — skipping figure.")
        return

    # 添加了 legend_loc 参数，默认 'lower right'
    def plot_one(rows, x_key, x_values_all, x_label, title,
                 default_x, fig_name, legend_loc='lower right'):
        """One figure, three lines: NDC, full, non-NDC."""
        if not rows:
            print(f"[skip] no data for {fig_name}")
            return

        fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300, facecolor='white')
        ax.set_facecolor('white')

        xs       = [r[x_key]            for r in rows]
        ys_ndc   = [r['ndc_acc']*100    for r in rows]
        ys_full  = [r['full_acc']*100   for r in rows]
        ys_non   = [r['non_ndc_acc']*100 for r in rows]

        # 统一的配色方案
        ax.plot(xs, ys_ndc,  marker='D', linestyle='-', linewidth=2.4, markersize=8,
                color='#2BA89E', label='NDC subset acc',   zorder=4)
        ax.plot(xs, ys_full, marker='s', linestyle='--', linewidth=1.6, markersize=7,
                color='#E45A5A', label='Full acc',          zorder=3)
        ax.plot(xs, ys_non,  marker='^', linestyle='--', linewidth=1.6, markersize=7,
                color='#F0B860', label='Non-NDC acc',       zorder=2)

        # Mark default (vertical dotted line + text label inside the plot)
        ax.axvline(x=default_x, color='#555555', linestyle=':',
                   linewidth=1, alpha=0.7, zorder=1)
        # Place "default" label near the top of the y-range, just to the right
        # of the line, so it's always visible regardless of curve shape.
        y_min, y_max = ax.get_ylim()
        y_label = y_min + 0.92 * (y_max - y_min)
        ax.text(default_x, y_label, ' default',
                color='#555555', fontsize=10, va='top', ha='left',
                style='italic')

        # Aesthetics with bold fonts for labels
        ax.set_xlabel(x_label, fontsize=13, fontweight='bold', labelpad=4)
        ax.set_ylabel('Label pre-correction accuracy (%)', fontsize=13, fontweight='bold', labelpad=4)
        ax.set_title(title, fontsize=14, pad=8, fontweight='bold')
        
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, color='#D0D0D0')
        ax.set_axisbelow(True)
        ax.set_xticks(x_values_all)
        
        # Spines / Borders
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color('#333333')

        # Ticks
        ax.tick_params(axis='both', which='both', length=3, width=0.8,
                       color='#333333', pad=4, direction='out')

        # Legend (使用传入的 legend_loc 参数)
        legend = ax.legend(loc=legend_loc, frameon=True, edgecolor='#333333', facecolor='white')
        legend.get_frame().set_linewidth(0.8)

        fig.tight_layout()
        pdf = os.path.join(args.results_dir, f'{fig_name}.pdf')
        png = os.path.join(args.results_dir, f'{fig_name}.png')
        fig.savefig(pdf, bbox_inches='tight', dpi=300, facecolor='white')
        fig.savefig(png, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close(fig)
        print(f"[save] -> {pdf}")
        print(f"[save] -> {png}")

    plot_one(
        rows_n, 'N', n_values,
        'N (samples per sub-cluster)',
        'Sensitivity to N (τ = 0.4)',
        default_x=5,
        fig_name='figure_R4_2a',
    )
    plot_one(
        rows_tau, 'tau', tau_values,
        'τ (acceptance threshold)',
        'Sensitivity to τ (N = 5)',
        default_x=0.4,
        fig_name='figure_R4_2b',
        legend_loc='lower left'  # 将第二张图的图例移到左下角
    )


if __name__ == '__main__':
    main()