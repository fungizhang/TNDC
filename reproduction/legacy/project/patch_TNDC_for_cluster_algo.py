"""
Patch TNDC_mod_labels_mllm.py to add support for switching the clustering
algorithm beyond HDBSCAN. This is the experiment for R3.5 (clustering
stability / cross-cluster validation).

The patch:
  1. argparse: adds  --cluster_algo {hdbscan, dbscan, affinity_propagation}
                     --dbscan_eps           (DBSCAN only)
                     --dbscan_min_samples   (DBSCAN only)
                     --ap_damping            (AffinityPropagation only)
  2. main flow: replaces the hard-coded `hdbscan.HDBSCAN(...).fit_predict(...)`
                call site with a dispatch helper `_cluster_one_class(features, args)`
                that returns cluster_labels in the same {-1, 0, 1, 2, ...}
                convention HDBSCAN uses (-1 = noise / unclustered).

  AffinityPropagation does NOT produce -1 noise labels by default, so we
  treat its single output cluster as cluster 0 if it produces only one
  cluster; otherwise we keep its native labels.

Idempotent — re-running this script is a no-op.

Usage:
    python patch_TNDC_for_cluster_algo.py /path/to/TNDC_mod_labels_mllm.py
"""

import argparse
import os
import re
import sys


# ----------------------------------------------------------------------------
# Helper function inserted near the top of the module
# ----------------------------------------------------------------------------
HELPER_BLOCK = '''
def _cluster_one_class(features_np, args):
    """Dispatch the clustering call based on args.cluster_algo.

    Always returns a 1-D numpy array of cluster labels in {-1, 0, 1, ...}
    where -1 denotes unclustered / noise points (HDBSCAN convention).

    Available algorithms:
      hdbscan              (default — density-based, automatic K)
      dbscan               (classic density-based, automatic K via eps)
      affinity_propagation (message-passing, automatic K via similarity)
    """
    algo = getattr(args, 'cluster_algo', 'hdbscan')

    if algo == 'hdbscan':
        import hdbscan
        # HDBSCAN's BallTree backend rejects 'cosine'. Emulate cosine
        # distance via L2-normalize + euclidean (mathematically equivalent
        # for unit vectors: ||u-v||^2 = 2 - 2*cos(u, v)).
        if args.cluster_metric == 'cosine':
            norms = np.linalg.norm(features_np, axis=1, keepdims=True)
            norms = np.where(norms < 1e-12, 1.0, norms)
            features_for_clustering = features_np / norms
            effective_metric = 'euclidean'
        else:
            features_for_clustering = features_np
            effective_metric = args.cluster_metric
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=args.min_cluster_size,
            metric=effective_metric,
            cluster_selection_method='eom',
        )
        return clusterer.fit_predict(features_for_clustering)

    elif algo == 'dbscan':
        from sklearn.cluster import DBSCAN
        eps = getattr(args, 'dbscan_eps', 0.5)
        min_samples = getattr(args, 'dbscan_min_samples',
                              args.min_cluster_size)
        # sklearn's DBSCAN supports cosine/euclidean directly.
        clusterer = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=args.cluster_metric,
        )
        return clusterer.fit_predict(features_np)

    elif algo == 'affinity_propagation':
        from sklearn.cluster import AffinityPropagation
        damping = getattr(args, 'ap_damping', 0.9)
        # AffinityPropagation does not natively produce a noise label.
        # We treat its raw cluster IDs as the cluster labels directly. If
        # the algorithm fails to converge it may return -1 already; if not
        # we leave its output as-is. The downstream consumer's only
        # assumption is that -1 == "skip".
        clusterer = AffinityPropagation(
            damping=damping,
            max_iter=300,
            convergence_iter=15,
            random_state=0,
        )
        try:
            labels = clusterer.fit_predict(features_np)
        except Exception as e:
            print(f"  [AP fail] {e!r} -> treating as all-noise")
            return np.full(features_np.shape[0], -1, dtype=int)
        return labels

    else:
        raise ValueError(f"unknown cluster_algo: {algo!r}")
'''.strip()


# ----------------------------------------------------------------------------
# The old HDBSCAN call we replace
# ----------------------------------------------------------------------------
OLD_CALL = '''            class_features = feats_np[sample_indices]
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=args.min_cluster_size,
                metric=args.cluster_metric,
                cluster_selection_method='eom',
            )
            cluster_labels = clusterer.fit_predict(class_features)'''

NEW_CALL = '''            class_features = feats_np[sample_indices]
            cluster_labels = _cluster_one_class(class_features, args)'''


def patch_helper(text: str) -> str:
    if "_cluster_one_class" in text:
        print("  [skip] _cluster_one_class already present.")
        return text
    m = re.search(r"\n\ndef ", text)
    if not m:
        raise RuntimeError("Could not find a 'def ' anchor.")
    insertion = "\n\n" + HELPER_BLOCK + "\n"
    new_text = text[:m.start()] + insertion + text[m.start():]
    print("  [done] inserted _cluster_one_class helper.")
    return new_text


def patch_argparse(text: str) -> str:
    if "--cluster_algo" in text:
        print("  [skip] --cluster_algo already defined.")
        return text
    pattern = re.compile(
        r"(p\.add_argument\(\s*'--cluster_metric'.*?\)\s*\n)",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        raise RuntimeError("Could not locate --cluster_metric anchor.")
    insertion = (
        "    p.add_argument('--cluster_algo', type=str, default='hdbscan',\n"
        "                   choices=['hdbscan', 'dbscan', 'affinity_propagation'],\n"
        "                   help='Clustering algorithm. Default: hdbscan.')\n"
        "    p.add_argument('--dbscan_eps', type=float, default=0.5,\n"
        "                   help='DBSCAN eps parameter (used when cluster_algo=dbscan).')\n"
        "    p.add_argument('--dbscan_min_samples', type=int, default=None,\n"
        "                   help='DBSCAN min_samples. Default: equals min_cluster_size.')\n"
        "    p.add_argument('--ap_damping', type=float, default=0.9,\n"
        "                   help='AffinityPropagation damping (used when cluster_algo=affinity_propagation).')\n"
    )
    new_text = text[:m.end()] + insertion + text[m.end():]
    print("  [done] added --cluster_algo and friends to argparse.")
    return new_text


def patch_call_site(text: str) -> str:
    if "_cluster_one_class(class_features, args)" in text:
        print("  [skip] HDBSCAN call site already replaced.")
        return text
    if OLD_CALL not in text:
        raise RuntimeError(
            "Could not find the original HDBSCAN call site to replace. "
            "The file may already have been patched manually, or its "
            "structure differs from the expected version."
        )
    new_text = text.replace(OLD_CALL, NEW_CALL)
    print("  [done] replaced HDBSCAN call site with dispatcher.")
    return new_text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path', type=str)
    args = p.parse_args()

    if not os.path.isfile(args.path):
        print(f"[!!] file not found: {args.path}")
        sys.exit(1)

    backup = args.path + '.bak_cluster_algo'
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
    text = patch_call_site(text)

    if text != src:
        with open(args.path, 'w') as f:
            f.write(text)
        print(f"\n[done] patched {args.path}")
    else:
        print(f"\n[done] file already up to date — no changes written.")


if __name__ == '__main__':
    main()