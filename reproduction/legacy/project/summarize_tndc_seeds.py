"""
Summarize TNDC stats across multiple seeds.

Reads stats_*.json files produced by TNDC_mod_labels_mllm.py and prints:
  - per-seed key numbers (labels changed, open-set count, MLLM calls, timing)
  - aggregate statistics (mean, std, min, max, coefficient of variation)
  - per-class representative count stability across seeds (optional)

Usage:
    # default: glob all stats files for one tag in ./tndc_outputs
    python summarize_tndc_seeds.py \
        --pattern "./tndc_outputs/stats_webvision_mini_real_0.0_seed*_main.json"

    # or list explicitly
    python summarize_tndc_seeds.py --files file1.json file2.json ...

    # also dump a CSV for the paper appendix
    python summarize_tndc_seeds.py \
        --pattern "./tndc_outputs/stats_*main.json" \
        --csv summary.csv
"""

import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict


KEY_FIELDS = [
    # (path-in-blob, display-name, format-spec)
    ("results.n_labels_changed",      "labels_changed",   "{:>8d}"),
    ("results.corrected_count",       "corrected_count",  "{:>8d}"),
    ("results.open_set_count",        "open_set_count",   "{:>6d}"),
    ("results.total_samples",         "total_samples",    "{:>8d}"),
    ("results.orig_accuracy",         "orig_acc",         "{:>8}"),
    ("results.overall_accuracy",      "post_acc",         "{:>8}"),
    ("timing.mllm_calls",             "mllm_calls",       "{:>6d}"),
    ("timing.mllm_seconds",           "mllm_sec",         "{:>7.1f}"),
    ("timing.cluster_seconds",        "cluster_sec",      "{:>8.1f}"),
    ("timing.reassign_seconds",       "reassign_sec",     "{:>8.2f}"),
    ("timing.total_seconds",          "total_sec",        "{:>8.1f}"),
]


def get_nested(d, dotted_key, default=None):
    cur = d
    for k in dotted_key.split('.'):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def fmt_value(val, spec):
    if val is None:
        return "       -"
    try:
        return spec.format(val)
    except (ValueError, TypeError):
        return f"{str(val):>8}"


def extract_seed(path):
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def aggregate(values):
    """Robust aggregation that handles None and lists with <2 elements."""
    nums = [v for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    out = {
        "n":     len(nums),
        "mean":  statistics.fmean(nums),
        "min":   min(nums),
        "max":   max(nums),
    }
    if len(nums) > 1:
        out["std"] = statistics.stdev(nums)
        out["cv"] = out["std"] / out["mean"] if out["mean"] else 0.0
    else:
        out["std"] = 0.0
        out["cv"] = 0.0
    return out


def summarize_per_class_stability(blobs):
    """How stable is `class_representative_counts` across seeds?

    For each class, compute the std-deviation (across seeds) of how many
    representative samples TNDC picked. High std → TNDC arbitration is
    unstable on that class.
    """
    per_class = defaultdict(list)
    for b in blobs:
        crc = get_nested(b, "results.class_representative_counts", {}) or {}
        for c, n in crc.items():
            per_class[int(c)].append(int(n))

    rows = []
    for c in sorted(per_class.keys()):
        counts = per_class[c]
        if len(counts) < 2:
            continue
        mean = statistics.fmean(counts)
        std  = statistics.stdev(counts)
        cv   = std / mean if mean else 0.0
        rows.append((c, mean, std, cv, min(counts), max(counts)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", type=str,
                    default="./tndc_outputs/stats_*.json",
                    help="Glob pattern for stats JSON files. Ignored if --files given.")
    ap.add_argument("--files", nargs="+", default=None,
                    help="Explicit list of stats JSON files.")
    ap.add_argument("--csv", type=str, default=None,
                    help="Optional path to dump a per-seed CSV for the paper appendix.")
    ap.add_argument("--per_class", action="store_true",
                    help="Also print per-class representative-count stability.")
    args = ap.parse_args()

    files = args.files or sorted(glob.glob(args.pattern))
    if not files:
        print(f"[!] no files matched {args.pattern!r}")
        return

    print(f"\n=== TNDC seed summary  ({len(files)} files) ===\n")
    for f in files:
        print(f"  {f}")
    print()

    blobs = []
    for f in files:
        with open(f) as fh:
            blobs.append(json.load(fh))

    # ---- per-seed table -----------------------------------------------
    headers = ["seed"] + [name for _, name, _ in KEY_FIELDS]
    col_widths = [max(len(h), 8) for h in headers]

    print(" | ".join(f"{h:>{w}}" for h, w in zip(headers, col_widths)))
    print("-+-".join("-" * w for w in col_widths))

    for f, blob in zip(files, blobs):
        seed = extract_seed(f)
        row = [f"{seed:>{col_widths[0]}d}"]
        for (path, _name, spec), w in zip(KEY_FIELDS, col_widths[1:]):
            v = get_nested(blob, path)
            cell = fmt_value(v, spec).strip()
            row.append(f"{cell:>{w}}")
        print(" | ".join(row))

    # ---- aggregate row ------------------------------------------------
    print("-+-".join("-" * w for w in col_widths))
    for label in ("mean", "std", "min", "max", "cv(%)"):
        row = [f"{label:>{col_widths[0]}}"]
        for (path, _name, _spec), w in zip(KEY_FIELDS, col_widths[1:]):
            vals = [get_nested(b, path) for b in blobs]
            agg = aggregate(vals)
            if agg is None:
                row.append(f"{'-':>{w}}")
            elif label == "cv(%)":
                row.append(f"{agg['cv']*100:>{w}.2f}")
            else:
                # use 2 decimals for floats, integers when possible
                v = agg[label]
                if isinstance(v, float) and not v.is_integer():
                    row.append(f"{v:>{w}.2f}")
                else:
                    row.append(f"{int(v):>{w}d}")
        print(" | ".join(row))

    # ---- headline numbers ---------------------------------------------
    print("\n--- key takeaways ---")
    changed = aggregate([get_nested(b, "results.n_labels_changed") for b in blobs])
    open_ct = aggregate([get_nested(b, "results.open_set_count") for b in blobs])
    mllm_ct = aggregate([get_nested(b, "timing.mllm_calls") for b in blobs])

    if changed:
        print(f"  labels changed   : {changed['mean']:.0f} ± {changed['std']:.0f}  "
              f"(CV={changed['cv']*100:.2f}%, range [{changed['min']:.0f}, {changed['max']:.0f}])")
    if open_ct:
        print(f"  open-set flagged : {open_ct['mean']:.0f} ± {open_ct['std']:.0f}  "
              f"(CV={open_ct['cv']*100:.2f}%)")
    if mllm_ct:
        print(f"  MLLM calls       : {mllm_ct['mean']:.0f} ± {mllm_ct['std']:.0f}  "
              f"(CV={mllm_ct['cv']*100:.2f}%)")

    # Interpretive hint for the paper
    if changed and changed['cv'] is not None:
        cv_pct = changed['cv'] * 100
        print()
        if cv_pct < 2:
            print(f"  → CV(labels_changed)={cv_pct:.2f}% < 2%: "
                  f"TNDC arbitration is highly stable across seeds.")
            print(f"     Implication: downstream runs can use a single TNDC "
                  f"arbitration + 5 training seeds (saves MLLM cost).")
        elif cv_pct < 5:
            print(f"  → CV(labels_changed)={cv_pct:.2f}%: "
                  f"TNDC is reasonably stable. Recommend reporting MLLM-arbitration "
                  f"variance separately from training variance.")
        else:
            print(f"  → CV(labels_changed)={cv_pct:.2f}% > 5%: "
                  f"non-trivial MLLM sampling variance.")
            print(f"     Implication: the response letter should explicitly "
                  f"address this (Reviewer #4 will look here).")
    print()

    # ---- per-class stability (optional) -------------------------------
    if args.per_class:
        rows = summarize_per_class_stability(blobs)
        if rows:
            print("--- per-class representative-count stability "
                  "(top 10 most variable classes) ---")
            print(f"  {'cls':>4}  {'mean':>8}  {'std':>7}  {'cv%':>6}  "
                  f"{'min':>5}  {'max':>5}")
            rows.sort(key=lambda r: -r[3])  # sort by CV
            for c, mean, std, cv, mn, mx in rows[:10]:
                print(f"  {c:>4}  {mean:>8.1f}  {std:>7.1f}  "
                      f"{cv*100:>6.2f}  {mn:>5d}  {mx:>5d}")
            print()

    # ---- CSV dump -----------------------------------------------------
    if args.csv:
        import csv
        with open(args.csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(["seed", "file"] + [name for _, name, _ in KEY_FIELDS])
            for f, blob in zip(files, blobs):
                seed = extract_seed(f)
                row = [seed, os.path.basename(f)]
                for path, _name, _spec in KEY_FIELDS:
                    row.append(get_nested(blob, path))
                w.writerow(row)
        print(f"[csv] wrote {args.csv}")


if __name__ == "__main__":
    main()
