"""
Evaluate the 4 isolation-ablation variants for Reviewer #1 Comment 1
(R1.1 — Novelty justification).

For each variant, we compute label pre-correction accuracy:
    (1) on the full dataset
    (2) on the NDC-rich subset only  ← this is the key number for R1.1
    (3) on the non-NDC complement    ← sanity check

The 4 variants are:
    A. Clustering-only        (--no_mllm)              # HDBSCAN + centrality
    B. MLLM-only              (--no_clustering)        # Whole class → MLLM
    C. Naive baseline         (--no_clustering --no_mllm)  # No mechanism
    D. Full TNDC              (no flags)               # Full pipeline

Outputs:
    - results/table_R11.txt      (human-readable table for the rebuttal)
    - results/table_R11.csv      (machine-readable for further analysis)

Usage:
    python evaluate_R11_isolation.py \
        --ndc_file ndc_classes_c100_idn06.json \
        --variant_files \
            A:tndc_outputs/dino_mod_labels_cifar100_idn_0.6_seed42_R11_A.json \
            B:tndc_outputs/dino_mod_labels_cifar100_idn_0.6_seed42_R11_B.json \
            C:tndc_outputs/dino_mod_labels_cifar100_idn_0.6_seed42_R11_C.json \
            D:tndc_outputs/dino_mod_labels_cifar100_idn_0.6_seed42_R11_D.json
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch


VARIANT_FULL_NAMES = {
    'A':       'Prototype-only       (no clustering, no MLLM)',
    'B':       'Cluster-only        (HDBSCAN + centrality, no MLLM)',
    'B_prime': "Cluster-only        (HDBSCAN + largest sub-cluster, no MLLM; SDCN-style)",
    'C':       'MLLM-only            (whole class → per-sample MLLM filtering, K*N=50 calls)',
    'D':       'Full TNDC            (clustering + MLLM arbitration + balanced prototype)',
    # backward-compat aliases (old naming)
    'A_prime': "Cluster-only        (HDBSCAN + largest sub-cluster, no MLLM; SDCN-style)",
}


def load_clean_noisy(dataset_name, noise_mode, noise_ratio, seed):
    """Load clean and noisy labels using the same pipeline as TNDC."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    from dataloader import dataloader_cifar as dataloader
    path_map = {
        'cifar10':  '../../../dataset/cifar-10-batches-py',
        'cifar100': '../../../dataset/cifar-100-python',
    }
    loader = dataloader.cifar_dataloader(
        dataset_name,
        noise_mode=noise_mode,
        noise_ratio=noise_ratio,
        batch_size=64, num_workers=4,
        root_dir=path_map[dataset_name],
        model='dino',
    )
    train_loader = loader.run('train')
    return (np.array(train_loader.dataset.clean_label),
            np.array(train_loader.dataset.noise_label))


def evaluate_variant(corrected, clean, noisy, ndc_indices_set):
    """Return (full_acc, ndc_acc, non_ndc_acc, n_changed_total, n_changed_ndc)."""
    corrected = np.asarray(corrected)
    n = len(corrected)

    # Full accuracy
    full_acc = float((corrected == clean).mean())

    # NDC subset accuracy
    ndc_idx = np.array(sorted(ndc_indices_set), dtype=int)
    if len(ndc_idx) > 0:
        ndc_acc = float((corrected[ndc_idx] == clean[ndc_idx]).mean())
    else:
        ndc_acc = 0.0

    # Non-NDC complement
    non_ndc_idx = np.array(
        [i for i in range(n) if i not in ndc_indices_set], dtype=int
    )
    if len(non_ndc_idx) > 0:
        non_ndc_acc = float(
            (corrected[non_ndc_idx] == clean[non_ndc_idx]).mean()
        )
    else:
        non_ndc_acc = 0.0

    # How many labels did the method actually change?
    n_changed = int((corrected != noisy).sum())
    n_changed_ndc = int((corrected[ndc_idx] != noisy[ndc_idx]).sum()) \
                    if len(ndc_idx) > 0 else 0

    return full_acc, ndc_acc, non_ndc_acc, n_changed, n_changed_ndc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ndc_file', type=str, required=True,
                   help='JSON produced by identify_ndc_classes.py')
    p.add_argument('--variant_files', nargs='+', required=True,
                   help='List of NAME:PATH pairs, e.g. A:foo.json B:bar.json')
    p.add_argument('--output_dir', type=str, default='results')
    p.add_argument('--tag', type=str, default='R11')
    args = p.parse_args()

    # --- load NDC info ---
    with open(args.ndc_file) as f:
        ndc_info = json.load(f)
    print(f"[ndc] {ndc_info['dataset']} {ndc_info['noise_mode']}-"
          f"{ndc_info['noise_ratio']} | "
          f"{ndc_info['num_ndc_classes']}/{ndc_info['num_total_classes']} "
          f"NDC classes | "
          f"{ndc_info['ndc_subset_size']} NDC-subset samples")

    # --- load clean / noisy labels (must match the noise seed used by TNDC) ---
    clean, noisy = load_clean_noisy(
        ndc_info['dataset'], ndc_info['noise_mode'],
        ndc_info['noise_ratio'], ndc_info['seed'],
    )
    assert len(clean) == ndc_info['total_samples'], \
        f"Sample count mismatch: loaded {len(clean)} vs ndc file says " \
        f"{ndc_info['total_samples']}"

    # Sanity: the original (uncorrected) noisy labels should give us
    # a baseline accuracy on the NDC subset.
    ndc_set = set(ndc_info['ndc_subset_indices'])
    raw_full = float((noisy == clean).mean())
    raw_ndc  = float((noisy[np.array(sorted(ndc_set))] ==
                      clean[np.array(sorted(ndc_set))]).mean()) \
               if ndc_set else 0.0
    print(f"[raw noisy labels] full acc = {raw_full*100:.2f}%, "
          f"NDC acc = {raw_ndc*100:.2f}%\n")

    # --- evaluate each variant ---
    rows = []
    for spec in args.variant_files:
        if ':' not in spec:
            print(f"[skip] malformed spec: {spec!r} (need NAME:PATH)")
            continue
        name, path = spec.split(':', 1)
        if not os.path.isfile(path):
            print(f"[!!] file not found: {path}")
            continue
        with open(path) as f:
            corrected = json.load(f)
        if len(corrected) != len(clean):
            print(f"[!!] {name}: length mismatch "
                  f"({len(corrected)} vs {len(clean)}), skipping")
            continue

        full_acc, ndc_acc, non_ndc_acc, n_chg, n_chg_ndc = evaluate_variant(
            corrected, clean, noisy, ndc_set
        )
        rows.append({
            'variant': name,
            'full_name': VARIANT_FULL_NAMES.get(name, name),
            'file': path,
            'full_acc': full_acc,
            'ndc_acc':  ndc_acc,
            'non_ndc_acc': non_ndc_acc,
            'n_changed_total': n_chg,
            'n_changed_ndc': n_chg_ndc,
            'gain_over_C_ndc': None,  # filled below
        })

    if not rows:
        print("[!!] no variants evaluated; abort")
        return

    # Compute gain over the naive baseline (variant A, Prototype-only).
    base_A = next((r for r in rows if r['variant'] == 'A'), None)
    if base_A is not None:
        for r in rows:
            r['gain_over_C_ndc'] = r['ndc_acc'] - base_A['ndc_acc']
    # Backward-compat: also support old-style C-as-baseline output if A absent
    if base_A is None:
        base_A = next((r for r in rows if r['variant'] == 'C'), None)
        if base_A is not None:
            for r in rows:
                r['gain_over_C_ndc'] = r['ndc_acc'] - base_A['ndc_acc']

    # --- print human-readable table ---
    os.makedirs(args.output_dir, exist_ok=True)
    txt_path = os.path.join(args.output_dir, f'table_{args.tag}.txt')

    def write_line(s, fh):
        print(s)
        fh.write(s + '\n')

    with open(txt_path, 'w') as fh:
        write_line("=" * 88, fh)
        write_line(f" Table R1.1: Isolation ablation on "
                   f"{ndc_info['dataset']} {ndc_info['noise_mode']}-"
                   f"{ndc_info['noise_ratio']}", fh)
        write_line("=" * 88, fh)
        write_line(f" Setting:  {ndc_info['num_ndc_classes']}/"
                   f"{ndc_info['num_total_classes']} classes are NDC, "
                   f"covering {ndc_info['ndc_subset_size']} samples "
                   f"({100*ndc_info['ndc_subset_size']/ndc_info['total_samples']:.1f}%)", fh)
        write_line(f" Raw noisy-label accuracy:  full={raw_full*100:.2f}%, "
                   f"NDC subset={raw_ndc*100:.2f}%", fh)
        write_line("=" * 88, fh)
        write_line("", fh)

        header = (f" {'Var':<4} {'Full acc':>10} {'NDC acc':>10} "
                  f"{'Non-NDC acc':>13} {'Δ over C (NDC)':>16}   {'Description'}")
        write_line(header, fh)
        write_line("-" * 88, fh)
        for r in sorted(rows, key=lambda x: ['A', 'B', 'B_prime', 'A_prime', 'C', 'D'].index(x['variant'])
                        if x['variant'] in ['A', 'B', 'B_prime', 'A_prime', 'C', 'D'] else 99):
            gain_str = (f"{r['gain_over_C_ndc']*100:+.2f}%"
                        if r['gain_over_C_ndc'] is not None else 'n/a')
            line = (f" {r['variant']:<4} "
                    f"{r['full_acc']*100:>9.2f}% "
                    f"{r['ndc_acc']*100:>9.2f}% "
                    f"{r['non_ndc_acc']*100:>12.2f}% "
                    f"{gain_str:>16}   {r['full_name']}")
            write_line(line, fh)
        write_line("-" * 88, fh)
        write_line("", fh)

        # Quick interpretation hint
        if base_A is not None:
            d_row  = next((r for r in rows if r['variant'] == 'D'), None)
            b_row  = next((r for r in rows if r['variant'] == 'B'), None)
            bp_row = next((r for r in rows if r['variant'] == 'B_prime'), None)
            # backward-compat: also recognise old A_prime
            if bp_row is None:
                bp_row = next((r for r in rows if r['variant'] == 'A_prime'), None)
            c_row  = next((r for r in rows if r['variant'] == 'C'), None)
            if d_row and b_row and c_row:
                write_line(" === Interpretation for R1.1 rebuttal ===", fh)
                write_line(f"   - Prototype-only (A) baseline on NDC subset:   "
                           f"{base_A['ndc_acc']*100:.2f}%", fh)
                write_line(f"   - Cluster-only, centrality (B):                "
                           f"{b_row['ndc_acc']*100:.2f}%   "
                           f"({(b_row['ndc_acc']-base_A['ndc_acc'])*100:+.2f}%)", fh)
                if bp_row:
                    write_line(f"   - Cluster-only, largest    (B'):               "
                               f"{bp_row['ndc_acc']*100:.2f}%   "
                               f"({(bp_row['ndc_acc']-base_A['ndc_acc'])*100:+.2f}%)", fh)
                write_line(f"   - MLLM-only, K*N=50          (C):              "
                           f"{c_row['ndc_acc']*100:.2f}%   "
                           f"({(c_row['ndc_acc']-base_A['ndc_acc'])*100:+.2f}%)", fh)
                write_line(f"   - Full TNDC                  (D):              "
                           f"{d_row['ndc_acc']*100:.2f}%   "
                           f"({(d_row['ndc_acc']-base_A['ndc_acc'])*100:+.2f}%)", fh)
                # Best individual component on NDC subset
                non_d_rows = [r for r in [b_row, bp_row, c_row] if r is not None]
                best_individual = max(non_d_rows, key=lambda r: r['ndc_acc'])
                gap = d_row['ndc_acc'] - best_individual['ndc_acc']
                write_line("", fh)
                if gap > 0.05:
                    write_line(f"   → Full TNDC outperforms the best individual "
                               f"component ({best_individual['variant']}: "
                               f"{best_individual['ndc_acc']*100:.2f}%) "
                               f"by {gap*100:.2f}% on the NDC subset.", fh)
                    write_line(f"     This supports R1.1: TNDC is a co-designed "
                               f"solution, not a simple integration.", fh)
                elif gap > 0.0:
                    write_line(f"   → Full TNDC outperforms the best individual "
                               f"component by only {gap*100:.2f}%.", fh)
                    write_line(f"     Consider rephrasing R1.1: emphasize the "
                               f"NDC discovery rather than component synergy.", fh)
                else:
                    write_line(f"   → Full TNDC does NOT clearly outperform the "
                               f"best individual component on NDC subset.", fh)
                    write_line(f"     STRONG WARNING: this experiment does not "
                               f"support the R1.1 rebuttal as written.", fh)
                write_line("", fh)

    # --- write CSV ---
    csv_path = os.path.join(args.output_dir, f'table_{args.tag}.csv')
    with open(csv_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['variant', 'description', 'json_file',
                    'full_acc', 'ndc_acc', 'non_ndc_acc',
                    'n_changed_total', 'n_changed_ndc',
                    'gain_over_C_ndc'])
        for r in rows:
            w.writerow([
                r['variant'], r['full_name'], r['file'],
                f"{r['full_acc']*100:.4f}",
                f"{r['ndc_acc']*100:.4f}",
                f"{r['non_ndc_acc']*100:.4f}",
                r['n_changed_total'], r['n_changed_ndc'],
                f"{r['gain_over_C_ndc']*100:.4f}" if r['gain_over_C_ndc'] is not None else '',
            ])
    print(f"\n[save] -> {txt_path}")
    print(f"[save] -> {csv_path}")


if __name__ == '__main__':
    main()
