"""
Patch TNDC_mod_labels_mllm.py to add per-class α (confidence ratio) support.

This is the experiment for Comment R3.4 — instead of using a single global
top_ratio for all classes, this patch allows three per-class strategies:

  - 'none' (default):  current behaviour — every predicted class keeps the
                        top `args.top_ratio` fraction of its samples.
  - 'elbow':           compute α_c per class via a distance-elbow heuristic
                        (the "max distance to chord" method on the sorted
                        intra-class distance curve).
  - 'oracle':          use the ground-truth clean labels to compute the
                        actual per-class clean ratio, and set
                        α_c = clean_count / total_count. This is a cheating
                        upper bound and is intended only as a reference;
                        when clean labels are unavailable (e.g. on
                        Clothing1M, WebVision), oracle silently falls back
                        to 'elbow'.

Edits are limited to:
  1. argparse:  add  --per_class_alpha {none,elbow,oracle}
  2. main():    in the confidence-aware correction block, branch on the
                new flag to pick `n_keep_c` per predicted class.

The patch is idempotent. Re-running this script is a no-op.

Usage:
    python patch_TNDC_for_per_class_alpha.py /path/to/TNDC_mod_labels_mllm.py
"""

import argparse
import os
import re
import sys


# ----------------------------------------------------------------------------
# Block A: helper function for the elbow heuristic. Inserted near the top of
# the module so the main() code below can call it.
# ----------------------------------------------------------------------------
ELBOW_HELPER = '''
def _per_class_alpha_elbow(distances_sorted):
    """Find the elbow index of a monotonically increasing distance curve.

    Uses the standard 'maximum distance to chord' method: the elbow is the
    point on the curve farthest (in perpendicular distance) from the chord
    connecting the first and last points. Returns an index in [1, n], so
    that callers can use it directly as `n_keep`.
    """
    n = len(distances_sorted)
    if n < 3:
        return n  # too few samples; keep all
    y = np.asarray(distances_sorted, dtype=np.float64)
    x = np.arange(n, dtype=np.float64)
    chord_dx = float(n - 1)
    chord_dy = float(y[-1] - y[0])
    chord_len = (chord_dx * chord_dx + chord_dy * chord_dy) ** 0.5
    if chord_len < 1e-12:
        return n
    # Perpendicular distances |((x-0)*chord_dy - (y - y[0])*chord_dx)| / chord_len
    perp = np.abs(x * chord_dy - (y - y[0]) * chord_dx) / chord_len
    idx = int(np.argmax(perp)) + 1  # +1 so n_keep includes the elbow point
    # Clamp to [1, n]
    return max(1, min(idx, n))
'''.strip()


# ----------------------------------------------------------------------------
# Block B: replacement for the confidence-aware correction loop.
# We replace the body that currently does the global top_ratio loop and add
# the three-way branch on args.per_class_alpha. clean_labels are passed via
# the local `clean_labels` torch tensor that already exists in main().
# ----------------------------------------------------------------------------
CORRECTION_OLD = '''    # ---- 3. confidence-aware correction ------------------------------
    top_ratio = 1.0 if args.no_confidence_correction else args.top_ratio

    pred_groups = defaultdict(list)
    for i, pred_cls, d in sample_dist:
        pred_groups[pred_cls].append((i, d))

    corrected_mask = np.zeros(N, dtype=bool)
    for pred_cls, items in pred_groups.items():
        items.sort(key=lambda x: x[1])
        n_keep = max(1, int(len(items) * top_ratio))
        for i, _ in items[:n_keep]:
            new_labels_np[i] = pred_cls
            corrected_mask[i] = True
'''

CORRECTION_NEW = '''    # ---- 3. confidence-aware correction ------------------------------
    top_ratio = 1.0 if args.no_confidence_correction else args.top_ratio

    pred_groups = defaultdict(list)
    for i, pred_cls, d in sample_dist:
        pred_groups[pred_cls].append((i, d))

    # Per-class α determination strategy (R3.4):
    #   'none'   -> use the global top_ratio for every class
    #   'elbow'  -> α_c from distance-elbow on this class's sorted distances
    #   'oracle' -> α_c = (# clean in this class) / (# total in this class),
    #               using ground-truth clean_labels (cheating upper bound).
    #               Falls back to 'elbow' if clean_labels is None.
    pca_mode = getattr(args, 'per_class_alpha', 'none')
    if args.no_confidence_correction:
        pca_mode = 'none'  # confidence correction is disabled altogether
    if pca_mode == 'oracle' and clean_labels is None:
        print('[per-class α] oracle requested but no clean labels available — '
              'falling back to elbow.')
        pca_mode = 'elbow'

    if pca_mode == 'oracle':
        _oracle_clean_np = clean_labels.cpu().numpy()

    corrected_mask = np.zeros(N, dtype=bool)
    _alpha_per_class = {}  # for logging
    for pred_cls, items in pred_groups.items():
        items.sort(key=lambda x: x[1])
        n_items = len(items)
        if pca_mode == 'none':
            n_keep = max(1, int(n_items * top_ratio))
            _alpha_per_class[pred_cls] = top_ratio
        elif pca_mode == 'elbow':
            distances_sorted = [d for _, d in items]
            n_keep = _per_class_alpha_elbow(distances_sorted)
            _alpha_per_class[pred_cls] = n_keep / max(n_items, 1)
        elif pca_mode == 'oracle':
            # Fraction of items in this predicted-class group whose ground-
            # truth clean label equals the predicted class. This is the
            # idealised α_c if we perfectly knew the clean ratio.
            n_clean_in_group = sum(
                1 for i, _ in items if int(_oracle_clean_np[i]) == int(pred_cls)
            )
            n_keep = max(1, n_clean_in_group)
            _alpha_per_class[pred_cls] = n_keep / max(n_items, 1)
        else:
            raise ValueError(f"unknown per_class_alpha mode: {pca_mode!r}")

        for i, _ in items[:n_keep]:
            new_labels_np[i] = pred_cls
            corrected_mask[i] = True

    if pca_mode != 'none' and _alpha_per_class:
        _alphas = np.array(list(_alpha_per_class.values()))
        print(f"[per-class α] mode={pca_mode}  "
              f"min={_alphas.min():.3f}  mean={_alphas.mean():.3f}  "
              f"max={_alphas.max():.3f}  (over {len(_alphas)} predicted classes)")
'''


def patch_helper(text: str) -> str:
    """Insert ELBOW_HELPER right before the first 'def ' in the file (after
    the imports). Idempotent."""
    if "_per_class_alpha_elbow" in text:
        print("  [skip] _per_class_alpha_elbow already present.")
        return text
    m = re.search(r"\n\ndef ", text)
    if not m:
        raise RuntimeError("Could not find an anchor 'def ' to insert before.")
    insertion = "\n\n" + ELBOW_HELPER + "\n"
    new_text = text[:m.start()] + insertion + text[m.start():]
    print("  [done] inserted _per_class_alpha_elbow helper.")
    return new_text


def patch_argparse(text: str) -> str:
    """Add --per_class_alpha choice argument."""
    if "--per_class_alpha" in text:
        print("  [skip] --per_class_alpha already defined.")
        return text
    # Anchor: insert right after --no_confidence_correction definition.
    pattern = re.compile(
        r"(p\.add_argument\(\s*'--no_confidence_correction'.*?\)\s*\n)",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        raise RuntimeError("Could not locate --no_confidence_correction anchor.")
    insertion = (
        "    p.add_argument('--per_class_alpha', type=str, default='none',\n"
        "                   choices=['none', 'elbow', 'oracle'],\n"
        "                   help='How to set per-class confidence ratio: '\n"
        "                        'none = use global top_ratio; '\n"
        "                        'elbow = distance-elbow per class; '\n"
        "                        'oracle = ground-truth clean ratio '\n"
        "                        '(requires clean labels).')\n"
    )
    new_text = text[:m.end()] + insertion + text[m.end():]
    print("  [done] added --per_class_alpha argument.")
    return new_text


def patch_correction_loop(text: str) -> str:
    """Replace the confidence-aware correction loop body."""
    if "pca_mode = getattr(args" in text:
        print("  [skip] correction loop already patched.")
        return text
    if CORRECTION_OLD not in text:
        raise RuntimeError(
            "Could not find the original confidence-aware correction loop "
            "to replace. The file may already have been patched manually, "
            "or its structure differs from the expected version."
        )
    new_text = text.replace(CORRECTION_OLD, CORRECTION_NEW)
    print("  [done] patched confidence-aware correction loop.")
    return new_text


def patch_stats(text: str) -> str:
    """Record the per-class-α mode in the stats dict if present. Optional."""
    # Find a stats dict construction (heuristic — best-effort, no failure)
    if "'per_class_alpha'" in text:
        return text
    pattern = re.compile(r"(stats\s*=\s*\{[^}]*'args':\s*vars\(args\)[^}]*\})",
                         re.DOTALL)
    m = pattern.search(text)
    if not m:
        # Stats dict format differs; silently skip.
        return text
    return text  # vars(args) already includes per_class_alpha, so nothing to do


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path', type=str)
    args = p.parse_args()

    if not os.path.isfile(args.path):
        print(f"[!!] file not found: {args.path}")
        sys.exit(1)

    backup = args.path + '.bak_per_class_alpha'
    if not os.path.exists(backup):
        with open(args.path) as f:
            src = f.read()
        with open(backup, 'w') as f:
            f.write(src)
        print(f"[backup] saved original to {backup}")
    else:
        print(f"[backup] {backup} already exists; not overwriting.")
        with open(args.path) as f:
            src = f.read()

    print("\n[patch] applying changes:")
    text = src
    text = patch_helper(text)
    text = patch_argparse(text)
    text = patch_correction_loop(text)
    text = patch_stats(text)

    if text != src:
        with open(args.path, 'w') as f:
            f.write(text)
        print(f"\n[done] patched {args.path}")
    else:
        print(f"\n[done] file already up to date — no changes written.")


if __name__ == '__main__':
    main()
