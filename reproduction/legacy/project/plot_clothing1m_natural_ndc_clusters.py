"""Visualize HDBSCAN subclusters for the two natural Clothing1M NDC classes.

This analysis uses only the official clean/noisy paired overlap and the cached
DINOv2 features. HDBSCAN is run with the same configuration as TNDC.
"""

import json
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


FEATURE_FILE = Path(
    "/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train/"
    "clothing1m_natural_pairs_dinov2_protocol.pth"
)
NOISY_LABEL_FILE = Path(
    "/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train/"
    "clothing1m_natural_noisy_labels.json"
)
OUTPUT_DIR = Path(
    "/mnt/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train/cluster_visualization"
)
NDC_CLASSES = (2, 4)  # Knitwear and Sweater in the official class order.


def cluster_purity(cluster_labels: np.ndarray, clean_labels: np.ndarray) -> float:
    total = len(cluster_labels)
    if total == 0:
        return float("nan")
    correct = 0
    for cluster_id in np.unique(cluster_labels):
        labels = clean_labels[cluster_labels == cluster_id]
        correct += np.bincount(labels).max()
    return correct / total


def cluster_composition(
    cluster_labels: np.ndarray, clean_labels: np.ndarray, class_names: list[str]
) -> list[dict]:
    records = []
    for cluster_id in sorted(int(x) for x in np.unique(cluster_labels) if x >= 0):
        labels = clean_labels[cluster_labels == cluster_id]
        counts = np.bincount(labels, minlength=len(class_names))
        order = np.argsort(counts)[::-1]
        majority = int(order[0])
        top = [
            {"clean_class": class_names[int(i)], "count": int(counts[i])}
            for i in order[:3]
            if counts[i] > 0
        ]
        records.append(
            {
                "cluster": cluster_id,
                "size": int(len(labels)),
                "majority_clean_class": class_names[majority],
                "purity": float(counts[majority] / len(labels)),
                "top_clean_sources": top,
            }
        )
    return records


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = torch.load(FEATURE_FILE, map_location="cpu", weights_only=False)
    features = payload["features"].float().numpy()
    clean_labels = payload["clean_labels"].long().numpy()
    class_names = list(payload["class_names"])
    noisy_labels = np.asarray(json.loads(NOISY_LABEL_FILE.read_text()), dtype=np.int64)

    figure, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), constrained_layout=True)
    clean_palette = plt.get_cmap("tab20", len(class_names))
    summaries = []

    for row, observed_class in enumerate(NDC_CLASSES):
        mask = noisy_labels == observed_class
        x = features[mask]
        y_clean = clean_labels[mask]

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=5,
            metric="correlation",
            cluster_selection_method="eom",
        )
        y_cluster = clusterer.fit_predict(x)
        assigned = y_cluster >= 0

        pca_dim = min(50, x.shape[0] - 1, x.shape[1])
        x_pca = PCA(n_components=pca_dim, random_state=42).fit_transform(x)
        embedding = TSNE(
            n_components=2,
            perplexity=min(30, max(5, (x.shape[0] - 1) // 3)),
            init="pca",
            learning_rate="auto",
            max_iter=1000,
            random_state=42,
        ).fit_transform(x_pca)

        ax = axes[row, 0]
        for label in np.unique(y_clean):
            idx = y_clean == label
            ax.scatter(
                embedding[idx, 0],
                embedding[idx, 1],
                s=9,
                alpha=0.72,
                color=clean_palette(int(label)),
                label=class_names[int(label)],
                linewidths=0,
            )
        ax.set_title(
            f"Observed noisy class: {class_names[observed_class]}\n"
            "Colored by official clean label"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=7, frameon=True, markerscale=1.6)

        ax = axes[row, 1]
        cluster_ids = [int(c) for c in np.unique(y_cluster) if c >= 0]
        cluster_palette = plt.get_cmap("tab20", max(1, len(cluster_ids)))
        if np.any(~assigned):
            idx = ~assigned
            ax.scatter(
                embedding[idx, 0], embedding[idx, 1], s=8, alpha=0.35,
                color="lightgray", label="HDBSCAN noise", linewidths=0
            )
        for color_index, cluster_id in enumerate(cluster_ids):
            idx = y_cluster == cluster_id
            ax.scatter(
                embedding[idx, 0],
                embedding[idx, 1],
                s=9,
                alpha=0.75,
                color=cluster_palette(color_index),
                label=f"Cluster {cluster_id}",
                linewidths=0,
            )
        ax.set_title(
            f"Observed noisy class: {class_names[observed_class]}\n"
            "Colored by TNDC HDBSCAN subcluster"
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if len(cluster_ids) <= 12:
            ax.legend(loc="best", fontsize=7, frameon=True, markerscale=1.6)

        summary = {
            "observed_noisy_class_id": int(observed_class),
            "observed_noisy_class": class_names[observed_class],
            "samples": int(mask.sum()),
            "hdbscan_clusters": len(cluster_ids),
            "hdbscan_noise_samples": int((~assigned).sum()),
            "hdbscan_noise_fraction": float((~assigned).mean()),
            "assigned_cluster_purity_against_clean_labels": float(
                cluster_purity(y_cluster[assigned], y_clean[assigned])
            ),
            "assigned_nmi_against_clean_labels": float(
                normalized_mutual_info_score(y_clean[assigned], y_cluster[assigned])
            ),
            "assigned_adjusted_rand_index": float(
                adjusted_rand_score(y_clean[assigned], y_cluster[assigned])
            ),
            "clusters": cluster_composition(y_cluster, y_clean, class_names),
        }
        summaries.append(summary)

    figure.suptitle(
        "Natural Clothing1M NDCs: official clean-label sources and TNDC subclusters",
        fontsize=15,
    )
    figure.savefig(OUTPUT_DIR / "clothing1m_natural_ndc_clusters.png", dpi=300)
    figure.savefig(OUTPUT_DIR / "clothing1m_natural_ndc_clusters.pdf")
    (OUTPUT_DIR / "clothing1m_natural_ndc_cluster_stats.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
