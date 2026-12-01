"""
TNDC variant: CLIP-based semantic arbitration.

This is the *control* version of TNDC_mod_labels_mllm.py used for Reviewer
#1's question: "Does the framework actually need an MLLM, or would CLIP
suffice?" (Exp 2.1A in the response plan.)

The ONLY difference from the MLLM version is the arbiter: instead of asking
Qwen2.5-VL "is this a {class}? answer True/False", we use CLIP zero-shot —
score the image against ALL class names and check whether `class_name` is
the top-1 (or above an absolute threshold).

Everything else (HDBSCAN, prototype construction, confidence-aware correction,
open-set filter, ablation flags, seeding, output JSONs) is byte-identical to
the MLLM version, so a direct A/B comparison is fair.

Usage:
    python TNDC_mod_labels_clip.py \\
        --dataset_name cifar100 --noise_mode idn --noise_ratio 0.4 \\
        --seed 42 --tag clip_arbiter

For BLIP-2: change --clip_model to a BLIP-2 HF id and swap the import below.
"""

import os
import sys
import time
import json
import gc
import argparse
import random
import warnings
from collections import defaultdict

import numpy as np
import torch
import hdbscan
from PIL import Image
from tqdm import tqdm

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================================
# CLI (mirror of MLLM version + CLIP-specific knobs)
# ============================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="TNDC label pre-correction (HDBSCAN + CLIP arbitration)"
    )
    # -- data ------------------------------------------------------------
    p.add_argument('--dataset_name', type=str, default='cifar100',
                   choices=['cifar10', 'cifar100'])
    p.add_argument('--noise_mode', type=str, default='idn',
                   choices=['sym', 'asym', 'idn', 'asym_var'])
    p.add_argument('--noise_ratio', type=float, default=0.2)
    p.add_argument('--feature_dir', type=str, default=None)
    p.add_argument('--image_dir', type=str, default=None)

    # -- reproducibility -------------------------------------------------
    p.add_argument('--seed', type=int, default=42)

    # -- CLIP arbiter ----------------------------------------------------
    p.add_argument('--clip_model', type=str, default='ViT-L/14',
                   help="CLIP model name (OpenAI CLIP). e.g. 'ViT-L/14', 'ViT-B/32'.")
    p.add_argument('--clip_template', type=str, default='a photo of a {}',
                   help='Prompt template for class-name embedding.')
    p.add_argument('--clip_decision', type=str, default='top1',
                   choices=['top1', 'absolute'],
                   help="'top1': accept iff target class is argmax over all classes. "
                        "'absolute': accept iff softmax prob > clip_abs_threshold.")
    p.add_argument('--clip_abs_threshold', type=float, default=0.5,
                   help="Used only when --clip_decision=absolute.")

    # -- TNDC hyperparams (identical to MLLM version) -------------------
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--N', type=int, default=5)
    p.add_argument('--threshold', type=float, default=0.4)
    p.add_argument('--min_representative_samples', type=int, default=1000)
    p.add_argument('--top_ratio', type=float, default=0.9)
    p.add_argument('--min_cluster_size', type=int, default=5)
    p.add_argument('--cluster_metric', type=str, default='correlation',
                   choices=['correlation', 'cosine', 'euclidean'])

    # -- ablation flags --------------------------------------------------
    p.add_argument('--no_clustering', action='store_true')
    p.add_argument('--no_arbiter', action='store_true',
                   help='Skip CLIP arbitration; pick representative cluster by '
                        'centrality heuristic. (Equivalent to --no_mllm in '
                        'the MLLM version.)')
    p.add_argument('--no_balanced_proto', action='store_true')
    p.add_argument('--no_confidence_correction', action='store_true')
    p.add_argument('--no_open_set_filter', action='store_true')
    p.add_argument('--open_set_percentile', type=float, default=99.0)

    # -- output ----------------------------------------------------------
    p.add_argument('--save_dir', type=str, default='./tndc_outputs')
    p.add_argument('--tag', type=str, default='clip',
                   help="Tag suffix in output filenames; default 'clip' so "
                        "outputs do not collide with MLLM-version outputs.")

    return p


# ============================================================================
# Reproducibility
# ============================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Class names (mirror of MLLM version)
# ============================================================================
CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
CIFAR100_NAMES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose",
    "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake",
    "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
    "tank", "telephone", "television", "tiger", "tractor", "train", "trout",
    "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman",
    "worm"
]

def humanize(name: str) -> str:
    return name.replace('_', ' ')


# ============================================================================
# Counters
# ============================================================================
class Counters:
    def __init__(self):
        self.arbiter_calls = 0
        self.arbiter_time = 0.0
        self.cluster_time = 0.0
        self.reassign_time = 0.0
        self.total_time = 0.0
COUNT = Counters()


# ============================================================================
# CLIP arbiter (drop-in replacement for MLLMArbiter)
# ============================================================================
class CLIPArbiter:
    """Zero-shot CLIP arbiter.

    Pre-computes text embeddings for every class once. For each image, we
    embed it, take softmax over all classes, and accept iff the probability
    for `class_name` satisfies the chosen rule (top-1 or absolute threshold).
    """

    def __init__(self, clip_model_name: str, class_names: list,
                 template: str = 'a photo of a {}',
                 decision: str = 'top1', abs_threshold: float = 0.5,
                 device: torch.device = None):
        try:
            import clip  # https://github.com/openai/CLIP
        except ImportError as e:
            raise ImportError(
                "openai-clip not installed. Run:\n"
                "  pip install ftfy regex tqdm\n"
                "  pip install git+https://github.com/openai/CLIP.git"
            ) from e

        self.device = device or torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        print(f"[CLIP] loading {clip_model_name} on {self.device} ...")
        self.model, self.preprocess = clip.load(clip_model_name,
                                                device=self.device)
        self.model.eval()

        self.class_names = class_names
        self.name_to_idx = {n: i for i, n in enumerate(class_names)}
        self.decision = decision
        self.abs_threshold = abs_threshold

        prompts = [template.format(humanize(n)) for n in class_names]
        with torch.no_grad():
            tokens = clip.tokenize(prompts).to(self.device)
            text_feat = self.model.encode_text(tokens).float()
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        self.text_features = text_feat   # [C, D]
        print(f"[CLIP] text embeddings: {tuple(text_feat.shape)}, "
              f"decision={decision}\n")

    @torch.no_grad()
    def judge(self, image: Image.Image, class_name: str) -> bool:
        global COUNT
        t0 = time.time()
        try:
            img_t = self.preprocess(image).unsqueeze(0).to(self.device)
            img_f = self.model.encode_image(img_t).float()
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            logits = (img_f @ self.text_features.T).squeeze(0)   # [C]

            target_idx = self.name_to_idx[class_name]
            if self.decision == 'top1':
                return int(logits.argmax().item()) == target_idx
            else:  # absolute
                probs = (100.0 * logits).softmax(dim=-1)
                return float(probs[target_idx].item()) > self.abs_threshold
        except Exception as e:
            print(f"[CLIP ERROR] class={class_name}: {e}")
            return False
        finally:
            COUNT.arbiter_calls += 1
            COUNT.arbiter_time += time.time() - t0


# ============================================================================
# NDC analysis (identical to MLLM version)
# ============================================================================
def analyze_noise_class_accuracy(clean_labels, noise_labels, num_classes):
    print("===== NDC analysis =====")
    clean_np = clean_labels.cpu().numpy()
    noise_np = noise_labels.cpu().numpy()
    stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    for c, n in zip(clean_np, noise_np):
        stats[int(n)]['total'] += 1
        if c == n:
            stats[int(n)]['correct'] += 1
    out = {}
    for c in range(num_classes):
        s = stats[c]
        ratio = (s['correct'] / s['total']) if s['total'] > 0 else 0.0
        out[c] = {'total': s['total'], 'correct': s['correct'], 'clean_ratio': ratio}
        print(f"  class {c:3d}: {s['total']:5d} samples, clean_ratio={ratio*100:.2f}%")
    print()
    return out


# ============================================================================
# Cluster representativeness
# ============================================================================
def is_representative_by_arbiter(arbiter: CLIPArbiter,
                                 sample_indices: list,
                                 noisy_label_idx: int,
                                 clean_labels_np: np.ndarray,
                                 image_paths: list,
                                 class_names: list,
                                 n_sample: int = 3,
                                 threshold: float = 0.6,
                                 rng: np.random.Generator = None,
                                 verbose: bool = False) -> float:
    if len(sample_indices) == 0:
        return 0.0
    if rng is None:
        rng = np.random.default_rng()

    n = min(n_sample, len(sample_indices))
    sampled = rng.choice(sample_indices, size=n, replace=False)

    class_name = class_names[noisy_label_idx]
    true_count = 0
    for idx in sampled:
        try:
            img = Image.open(image_paths[idx]).convert("RGB")
            if arbiter.judge(img, class_name):
                true_count += 1
        except Exception as e:
            if verbose:
                print(f"  [skip idx={idx}] {e}")
            continue
    return true_count / n if n > 0 else 0.0


def representative_by_centrality(features_np: np.ndarray,
                                 cluster_global_indices: list,
                                 class_mean: np.ndarray) -> float:
    if len(cluster_global_indices) == 0:
        return 0.0
    cluster_mean = features_np[cluster_global_indices].mean(axis=0)
    a = cluster_mean / (np.linalg.norm(cluster_mean) + 1e-8)
    b = class_mean / (np.linalg.norm(class_mean) + 1e-8)
    return float(max(0.0, np.dot(a, b)))


def hdbscan_cluster_analysis(features, noise_labels, clean_labels,
                             class_names, image_paths, arbiter, args, rng):
    global COUNT
    t_start = time.time()
    print("===== HDBSCAN + CLIP arbitration =====")
    print(f"  no_clustering={args.no_clustering}, no_arbiter={args.no_arbiter}, "
          f"K={args.K}, N={args.N}, threshold={args.threshold}, "
          f"min_cluster_size={args.min_cluster_size}, metric={args.cluster_metric}")

    noise_np = noise_labels.cpu().numpy()
    clean_np = clean_labels.cpu().numpy()
    feats_np = features.cpu().numpy()

    label_to_indices = defaultdict(list)
    for i, lbl in enumerate(noise_np):
        label_to_indices[int(lbl)].append(i)

    rep_per_class = {}
    cluster_stats = {}
    checked_per_class = {}

    for noisy_label in tqdm(sorted(label_to_indices.keys()),
                            desc="Per-class clustering"):
        sample_indices = label_to_indices[noisy_label]
        qualified_all = []
        n_qualified_clusters = 0
        checked = 0

        if len(sample_indices) < args.K * args.N:
            rep_per_class[noisy_label] = list(sample_indices)
            cluster_stats[noisy_label] = {
                "total_samples_in_class": len(sample_indices),
                "found_representative": True,
                "total_qualified_samples": len(sample_indices),
                "note": "too_few_samples_use_all",
            }
            checked_per_class[noisy_label] = 0
            continue

        if args.no_clustering:
            if not args.no_arbiter:
                ratio = is_representative_by_arbiter(
                    arbiter, sample_indices, noisy_label, clean_np,
                    image_paths, class_names,
                    n_sample=args.N, threshold=args.threshold, rng=rng,
                )
                checked = min(args.N, len(sample_indices))
                if ratio >= args.threshold:
                    qualified_all = list(sample_indices)
                    n_qualified_clusters = 1
            else:
                qualified_all = list(sample_indices)
                n_qualified_clusters = 1
        else:
            class_features = feats_np[sample_indices]
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=args.min_cluster_size,
                metric=args.cluster_metric,
                cluster_selection_method='eom',
            )
            cluster_labels = clusterer.fit_predict(class_features)

            counts = defaultdict(int)
            for lbl in cluster_labels:
                if lbl != -1:
                    counts[int(lbl)] += 1
            if not counts:
                rep_per_class[noisy_label] = list(sample_indices)
                cluster_stats[noisy_label] = {
                    "total_samples_in_class": len(sample_indices),
                    "found_representative": True,
                    "total_qualified_samples": len(sample_indices),
                    "note": "no_valid_clusters_use_all",
                }
                checked_per_class[noisy_label] = 0
                continue

            top_cluster_ids = [
                cid for cid, _ in
                sorted(counts.items(), key=lambda x: x[1], reverse=True)[:args.K]
            ]
            class_mean = class_features.mean(axis=0)

            for cid in top_cluster_ids:
                in_class_idx = np.where(cluster_labels == cid)[0]
                global_idx = [sample_indices[i] for i in in_class_idx]
                if len(global_idx) == 0:
                    continue

                if args.no_arbiter:
                    ratio = representative_by_centrality(
                        feats_np, global_idx, class_mean
                    )
                else:
                    ratio = is_representative_by_arbiter(
                        arbiter, global_idx, noisy_label, clean_np,
                        image_paths, class_names,
                        n_sample=args.N, threshold=args.threshold, rng=rng,
                    )
                    checked += min(args.N, len(global_idx))

                if ratio >= args.threshold:
                    qualified_all.extend(global_idx)
                    n_qualified_clusters += 1

        if qualified_all:
            if len(qualified_all) > args.min_representative_samples:
                qualified_all = rng.choice(
                    qualified_all,
                    size=args.min_representative_samples,
                    replace=False,
                ).tolist()
        else:
            qualified_all = list(sample_indices)

        rep_per_class[noisy_label] = qualified_all
        cluster_stats[noisy_label] = {
            "total_samples_in_class": len(sample_indices),
            "found_representative": len(qualified_all) > 0,
            "total_checked_samples": checked,
            "total_qualified_samples": len(qualified_all),
            "num_qualified_clusters": n_qualified_clusters,
        }
        checked_per_class[noisy_label] = checked

    COUNT.cluster_time += time.time() - t_start
    print(f"  total CLIP-checked samples = {sum(checked_per_class.values())}\n")
    return cluster_stats, checked_per_class, rep_per_class


# ============================================================================
# Reassignment (identical body to MLLM version)
# ============================================================================
def reassign_labels_by_centroid(features, noise_labels, clean_labels,
                                rep_per_class, args, device):
    global COUNT
    t_start = time.time()

    noise_np = noise_labels.cpu().numpy()
    clean_np = clean_labels.cpu().numpy()
    feats_np = features.cpu().numpy()
    N = feats_np.shape[0]
    new_labels_np = noise_np.copy()

    label_to_indices = defaultdict(list)
    for i, lbl in enumerate(noise_np):
        label_to_indices[int(lbl)].append(i)

    centroids = {}
    rep_count = {}
    for c, indices in label_to_indices.items():
        if args.no_balanced_proto:
            centroids[c] = feats_np[indices].mean(axis=0)
            rep_count[c] = len(indices)
        else:
            rep = rep_per_class.get(c, indices)
            if len(rep) == 0:
                rep = indices
            centroids[c] = feats_np[rep].mean(axis=0)
            rep_count[c] = len(rep)

    classes_sorted = sorted(centroids.keys())
    cls_map = {i: c for i, c in enumerate(classes_sorted)}
    feats_t = torch.from_numpy(feats_np).float().to(device)
    cent_t = torch.from_numpy(
        np.stack([centroids[c] for c in classes_sorted])
    ).float().to(device)
    f_centered = feats_t - feats_t.mean(dim=1, keepdim=True)
    c_centered = cent_t - cent_t.mean(dim=1, keepdim=True)
    f_norm = torch.nn.functional.normalize(f_centered, p=2, dim=1)
    c_norm = torch.nn.functional.normalize(c_centered, p=2, dim=1)
    cos_sim = torch.mm(f_norm, c_norm.T)
    distances = 1.0 - cos_sim
    min_dist, best_idx = distances.min(dim=1)
    min_dist_np = min_dist.cpu().numpy()
    best_idx_np = best_idx.cpu().numpy()
    sample_dist = [
        (i, cls_map[int(best_idx_np[i])], float(min_dist_np[i])) for i in range(N)
    ]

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

    open_set_mask = np.zeros(N, dtype=bool)
    if not args.no_open_set_filter:
        cutoff = np.percentile(min_dist_np, args.open_set_percentile)
        open_set_mask = min_dist_np > cutoff

    overall_correct = int(np.sum(new_labels_np == clean_np))
    overall_acc = overall_correct / N
    orig_acc = int(np.sum(noise_np == clean_np)) / N

    per_class = defaultdict(lambda: {'correct': 0, 'total': 0})
    for i in range(N):
        per_class[int(clean_np[i])]['total'] += 1
        if int(clean_np[i]) == int(new_labels_np[i]):
            per_class[int(clean_np[i])]['correct'] += 1
    per_class_acc = {
        c: (s['correct'] / s['total'] if s['total'] > 0 else 0.0)
        for c, s in per_class.items()
    }

    print(f"  pre-correction label accuracy : {orig_acc*100:.2f}%")
    print(f"  post-correction label accuracy: {overall_acc*100:.2f}%")
    print(f"  open-set flagged samples      : {int(open_set_mask.sum())} "
          f"({100*open_set_mask.mean():.2f}%)")

    COUNT.reassign_time += time.time() - t_start

    results = {
        'orig_accuracy': orig_acc,
        'overall_accuracy': overall_acc,
        'total_samples': int(N),
        'per_class_accuracy': per_class_acc,
        'class_representative_counts': {int(k): int(v) for k, v in rep_count.items()},
        'open_set_count': int(open_set_mask.sum()),
        'corrected_count': int(corrected_mask.sum()),
    }
    return results, new_labels_np, open_set_mask


# ============================================================================
# I/O
# ============================================================================
def load_features_and_labels(args, device):
    if args.dataset_name in ('cifar10', 'cifar100'):
        from dataloader import dataloader_cifar as dataloader
        path_map = {
            'cifar10':  '../../../dataset/cifar-10-batches-py',
            'cifar100': '../../../dataset/cifar-100-python',
        }
        loader = dataloader.cifar_dataloader(
            args.dataset_name,
            noise_mode=args.noise_mode,
            noise_ratio=args.noise_ratio,
            batch_size=64, num_workers=8,
            root_dir=path_map[args.dataset_name],
            model='dino',
        )
        train_loader = loader.run('train')
        noise_label = torch.tensor(train_loader.dataset.noise_label).to(device)
        clean_label = torch.tensor(train_loader.dataset.clean_label).to(device)
        num_class = 10 if args.dataset_name == 'cifar10' else 100
        class_names = CIFAR10_NAMES if args.dataset_name == 'cifar10' else CIFAR100_NAMES
    else:
        raise NotImplementedError(args.dataset_name)

    feature_dir = (args.feature_dir
                   or f'./saved_features/{args.dataset_name}_features_no_aug.pth')
    ckpt = torch.load(feature_dir, map_location=device)
    features = ckpt['features'].to(device)
    print(f"[data] features={tuple(features.shape)}, classes={num_class}")
    return features, noise_label, clean_label, num_class, class_names


def discover_image_paths(args):
    image_dir = (args.image_dir
                 or f'./datasets/{args.dataset_name}_images/train')
    if not os.path.isdir(image_dir):
        print(f"[WARN] image dir not found: {image_dir}")
        return []
    paths = sorted([
        os.path.join(image_dir, f) for f in os.listdir(image_dir)
        if f.endswith(('.png', '.jpg', '.jpeg'))
    ])
    print(f"[data] found {len(paths)} images in {image_dir}")
    return paths


def save_outputs(args, new_labels_np, open_set_mask, results, cluster_stats,
                 ndc_stats):
    os.makedirs(args.save_dir, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    base = (f"{args.dataset_name}_{args.noise_mode}_{args.noise_ratio}"
            f"_seed{args.seed}{suffix}")

    label_file = os.path.join(args.save_dir, f"dino_mod_labels_{base}.json")
    with open(label_file, 'w') as f:
        json.dump([int(x) for x in new_labels_np], f)
    print(f"[save] corrected labels → {label_file}")

    open_file = os.path.join(args.save_dir, f"open_set_mask_{base}.json")
    with open(open_file, 'w') as f:
        json.dump([bool(x) for x in open_set_mask], f)

    stats_file = os.path.join(args.save_dir, f"stats_{base}.json")
    blob = {
        'args': vars(args),
        'arbiter': 'CLIP',
        'timing': {
            'arbiter_calls':   COUNT.arbiter_calls,
            'arbiter_seconds': COUNT.arbiter_time,
            'cluster_seconds': COUNT.cluster_time,
            'reassign_seconds': COUNT.reassign_time,
            'total_seconds':    COUNT.total_time,
        },
        'results': results,
        'ndc_stats': ndc_stats,
        'cluster_stats': cluster_stats,
    }
    with open(stats_file, 'w') as f:
        json.dump(blob, f, indent=2)
    print(f"[save] stats           → {stats_file}\n")


# ============================================================================
# Main
# ============================================================================
def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device}, seed={args.seed}\n")

    t0 = time.time()
    features, noise_label, clean_label, num_class, class_names = \
        load_features_and_labels(args, device)
    image_paths = discover_image_paths(args)

    ndc_stats = analyze_noise_class_accuracy(clean_label, noise_label, num_class)

    arbiter = None
    if not args.no_arbiter:
        if len(image_paths) == 0:
            raise RuntimeError("CLIP enabled but no images found. "
                               "Pass --image_dir or use --no_arbiter.")
        arbiter = CLIPArbiter(
            args.clip_model, class_names,
            template=args.clip_template,
            decision=args.clip_decision,
            abs_threshold=args.clip_abs_threshold,
            device=device,
        )

    cluster_stats, _, rep_per_class = hdbscan_cluster_analysis(
        features, noise_label, clean_label,
        class_names, image_paths, arbiter, args, rng,
    )

    results, new_labels_np, open_set_mask = reassign_labels_by_centroid(
        features, noise_label, clean_label,
        rep_per_class, args, device,
    )

    COUNT.total_time = time.time() - t0
    print(f"\n[time] CLIP     : {COUNT.arbiter_time:7.1f}s   "
          f"({COUNT.arbiter_calls} calls)")
    print(f"[time] cluster  : {COUNT.cluster_time:7.1f}s")
    print(f"[time] reassign : {COUNT.reassign_time:7.1f}s")
    print(f"[time] TOTAL    : {COUNT.total_time:7.1f}s")

    save_outputs(args, new_labels_np, open_set_mask,
                 results, cluster_stats, ndc_stats)


if __name__ == "__main__":
    main()
