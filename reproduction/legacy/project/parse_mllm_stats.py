"""
Parse TNDC stats JSON files to compute MLLM acceptance / rejection statistics
across all noisy classes. Used to support the response to Comment R4.4
(failure modes when MLLM misidentifies).

Reports:
  - total #classes / NDC #classes
  - sub-cluster acceptance distribution per class (how many of the top-K=10
    sub-clusters per class are accepted by the MLLM τ-threshold)
  - mean / median / std of acceptance rate
  - tail: how many classes had 0 / 1 / 2 accepted sub-clusters (potential
    risk if MLLM misidentifies the few accepted ones)
  - per-class qualifying sample count
"""

import argparse
import json
import os
import sys
from collections import Counter


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stats_file', required=True,
                   help='Path to tndc_outputs/stats_<dataset>_<config>.json')
    p.add_argument('--ndc_file', default=None,
                   help='Optional NDC subset JSON to compute NDC-vs-non-NDC stats.')
    p.add_argument('--K', type=int, default=10,
                   help='Top-K used (should match the run; default 10).')
    args = p.parse_args()

    if not os.path.isfile(args.stats_file):
        print(f"[!!] not found: {args.stats_file}")
        sys.exit(1)

    with open(args.stats_file) as f:
        stats = json.load(f)

    cs = stats.get('cluster_stats', {})
    if not cs:
        print("[!!] no cluster_stats in stats file.")
        sys.exit(1)

    # NDC class set (optional)
    ndc_classes = None
    if args.ndc_file and os.path.isfile(args.ndc_file):
        with open(args.ndc_file) as f:
            ndc_info = json.load(f)
        ndc_classes = set(int(c) for c in ndc_info.get('ndc_classes', []))
        print(f"[ndc] loaded {len(ndc_classes)} NDC classes from {args.ndc_file}")

    n_classes = len(cs)
    qualifying_clusters = []
    qualifying_samples  = []
    classes_with_0      = []
    classes_with_1      = []
    classes_with_2plus  = []
    note_counts = Counter()

    ndc_qualifying = []
    non_ndc_qualifying = []

    for cls_key, info in cs.items():
        cls = int(cls_key)
        nq = info.get('num_qualified_clusters', None)
        if 'note' in info:
            note_counts[info['note']] += 1
            # In fallback branches, num_qualified_clusters may not be set;
            # treat 'too_few_samples_use_all' / 'no_valid_clusters_use_all'
            # as "no MLLM filtering applied". Skip from the acceptance stats.
            continue

        qualifying_clusters.append(nq if nq is not None else 0)
        qualifying_samples.append(info.get('total_qualified_samples', 0))

        if nq == 0:
            classes_with_0.append(cls)
        elif nq == 1:
            classes_with_1.append(cls)
        else:
            classes_with_2plus.append(cls)

        if ndc_classes is not None:
            if cls in ndc_classes:
                ndc_qualifying.append(nq if nq is not None else 0)
            else:
                non_ndc_qualifying.append(nq if nq is not None else 0)

    n_normal = len(qualifying_clusters)

    print()
    print("=" * 76)
    print(f" MLLM acceptance statistics  ({args.stats_file})")
    print("=" * 76)
    print(f"  total classes:                {n_classes}")
    print(f"  classes in normal MLLM flow:  {n_normal}")
    if note_counts:
        for note, cnt in note_counts.items():
            print(f"    [fallback]  {note}:  {cnt} classes")
    print()

    if qualifying_clusters:
        import statistics
        qc = qualifying_clusters
        print("  Accepted sub-clusters per class (out of top-K = "
              f"{args.K}):")
        print(f"    mean:   {statistics.mean(qc):.2f}")
        print(f"    median: {statistics.median(qc):.1f}")
        print(f"    stdev:  {statistics.pstdev(qc):.2f}")
        print(f"    min:    {min(qc)}")
        print(f"    max:    {max(qc)}")
        print(f"    mean acceptance rate: "
              f"{100 * statistics.mean(qc) / args.K:.1f}%")
        print()
        print(f"  Classes with 0 accepted sub-clusters: "
              f"{len(classes_with_0)} ({100*len(classes_with_0)/n_normal:.1f}%)")
        print(f"  Classes with 1 accepted sub-cluster:  "
              f"{len(classes_with_1)} ({100*len(classes_with_1)/n_normal:.1f}%)")
        print(f"  Classes with >=2 accepted sub-clusters: "
              f"{len(classes_with_2plus)} "
              f"({100*len(classes_with_2plus)/n_normal:.1f}%)")
        # Distribution
        dist = Counter(qc)
        print()
        print("  Histogram (acceptance count -> #classes):")
        for k in range(args.K + 1):
            n = dist.get(k, 0)
            bar = '#' * min(n, 60)
            print(f"    {k:>2d}:  {n:>3d}  {bar}")
        print()

    if qualifying_samples:
        import statistics
        qs = qualifying_samples
        print(f"  Qualifying samples per class (input to balanced prototype):")
        print(f"    mean:   {statistics.mean(qs):.0f}")
        print(f"    median: {statistics.median(qs):.0f}")
        print(f"    min:    {min(qs)}")
        print(f"    max:    {max(qs)}")
        print()

    if ndc_classes is not None and ndc_qualifying:
        import statistics
        print(f"  NDC-class acceptance:")
        print(f"    mean accepted clusters: "
              f"{statistics.mean(ndc_qualifying):.2f}")
        print(f"    mean acceptance rate:   "
              f"{100*statistics.mean(ndc_qualifying)/args.K:.1f}%")
        print(f"    classes with 0 accepted: "
              f"{sum(1 for x in ndc_qualifying if x==0)}/"
              f"{len(ndc_qualifying)}")
        print()
        print(f"  Non-NDC-class acceptance:")
        print(f"    mean accepted clusters: "
              f"{statistics.mean(non_ndc_qualifying):.2f}")
        print(f"    mean acceptance rate:   "
              f"{100*statistics.mean(non_ndc_qualifying)/args.K:.1f}%")
        print(f"    classes with 0 accepted: "
              f"{sum(1 for x in non_ndc_qualifying if x==0)}/"
              f"{len(non_ndc_qualifying)}")
        print()

    print("=" * 76)


if __name__ == '__main__':
    main()
