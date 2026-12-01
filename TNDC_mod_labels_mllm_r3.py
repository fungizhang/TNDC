"""
TNDC: Label Pre-Correction via MLLM-Assisted Semantic Prototype Construction

This refactor of the original `TNDC_mod_labels_mllm.py` adds:
  1.  Reproducibility:  --seed controls all randomness (numpy / torch / random / cuda).
  2.  Parametrization:  --mllm_path, --prompt_template, hyperparams (N, threshold,
      top_ratio, K, min_cluster_size, metric, etc.) all exposed via argparse.
  3.  Timing & cost:    wall-clock + MLLM-call counters reported in the final JSON.
  4.  Ablation flags:   --no_clustering / --no_mllm / --no_balanced_proto /
                        --no_confidence_correction / --no_open_set_filter
  5.  Output:           writes corrected labels to JSON + a stats JSON for paper tables.

The default behaviour (no flags set) reproduces the original pipeline.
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

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================================
# CLI
# ============================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="TNDC label pre-correction (HDBSCAN + MLLM arbitration)"
    )
    # -- data ------------------------------------------------------------
    p.add_argument('--dataset_name', type=str, default='cifar100',
                   choices=['cifar10', 'cifar100', 'webvision_mini', 'clothing1m'])
    p.add_argument('--noise_mode', type=str, default='idn',
                   choices=['sym', 'asym', 'idn', 'asym_var', 'real'],
                   help="Use 'real' for datasets with intrinsic web noise "
                        "(WebVision/Clothing1M); ignored for synthetic-noise "
                        "experiments.")
    p.add_argument('--noise_ratio', type=float, default=0.2,
                   help="Synthetic noise ratio. Set to 0.0 for real-noise "
                        "datasets (the value is just used to namespace outputs).")
    p.add_argument('--feature_dir', type=str, default=None,
                   help='Path to .pth file with extracted features. '
                        'Default: ./saved_features/{dataset}_features_no_aug.pth')
    p.add_argument('--image_dir', type=str, default=None,
                   help='Directory with training images for MLLM input. '
                        'Default for CIFAR: ./datasets/{dataset}_images/train. '
                        'For webvision_mini: pass the WebVision root '
                        '(containing google/, info/, val_images_256/ ...).')
    p.add_argument('--webvision_num_class', type=int, default=50,
                   help='Number of WebVision classes (50 for mini-WebVision).')

    p.add_argument('--cached_image_root', default=None, help='Original root of absolute Clothing1M paths in an archived feature bundle; used with --image_dir to relocate.')
    p.add_argument('--data_root', default=None, help='CIFAR pickle directory; defaults to ./datasets/cifar-10-batches-py or cifar-100-python.')
    p.add_argument('--noise_file', default='', help='Existing noisy-label JSON; preserve the original cache for exact paper replay.')
    p.add_argument('--device', default=None, help='Feature device, e.g. cpu or cuda:0. Set CUDA_VISIBLE_DEVICES before starting GPU jobs.')

    # -- reproducibility -------------------------------------------------
    p.add_argument('--seed', type=int, default=42,
                   help='Master seed: controls numpy / torch / random / cuda.')

    # -- MLLM ------------------------------------------------------------
    p.add_argument('--mllm_path', type=str,
                   default='./pretrained/Qwen2.5-VL-7B-Instruct',
                   help='HF-format directory of the MLLM (Qwen2.5-VL by default).')
    p.add_argument('--mllm_max_new_tokens', type=int, default=16)
    p.add_argument('--prompt_template', type=str, default='default',
                   choices=['default', 'strict', 'lenient', 'cot'],
                   help='Prompt variant for MLLM arbitration (Exp 7.2).')

    # -- TNDC hyperparams -----------------------------------------------
    p.add_argument('--K', type=int, default=10,
                   help='Top-K largest sub-clusters to evaluate per class.')
    p.add_argument('--N', type=int, default=5,
                   help='Number of MLLM samples per sub-cluster.')
    p.add_argument('--threshold', type=float, default=0.4,
                   help='MLLM "True"-ratio threshold for a cluster to qualify.')
    p.add_argument('--min_representative_samples', type=int, default=1000,
                   help='Cap on representative samples per class.')
    p.add_argument('--top_ratio', type=float, default=0.9,
                   help='Confidence-aware correction ratio (per pred-class).')
    p.add_argument('--min_cluster_size', type=int, default=5,
                   help='HDBSCAN min_cluster_size.')
    p.add_argument('--cluster_metric', type=str, default='correlation',
                   choices=['correlation', 'cosine', 'euclidean'])

    p.add_argument('--cluster_algo', type=str, default='hdbscan',
                   choices=['hdbscan', 'dbscan', 'affinity_propagation'],
                   help='Clustering algorithm. Default: hdbscan.')
    p.add_argument('--dbscan_eps', type=float, default=0.5,
                   help='DBSCAN eps parameter (used when cluster_algo=dbscan).')
    p.add_argument('--dbscan_min_samples', type=int, default=None,
                   help='DBSCAN min_samples. Default: equals min_cluster_size.')
    p.add_argument('--ap_damping', type=float, default=0.9,
                   help='AffinityPropagation damping (used when cluster_algo=affinity_propagation).')
    # -- ablation flags --------------------------------------------------
    p.add_argument('--no_clustering', action='store_true',
                   help='Skip HDBSCAN; treat each whole class as a single cluster '
                        'and let MLLM arbitrate.')
    p.add_argument('--no_mllm', action='store_true',
                   help='Skip MLLM arbitration; pick representative cluster by '
                        'small-loss / largest-cluster heuristic.')
    p.add_argument('--no_balanced_proto', action='store_true',
                   help='Use mean of ALL samples in noisy class as prototype, '
                        'rather than only representative samples.')
    p.add_argument('--no_confidence_correction', action='store_true',
                   help='Set top_ratio=1.0 (correct every sample to its nearest '
                        'centroid).')
    p.add_argument('--per_class_alpha', type=str, default='none',
                   choices=['none', 'elbow', 'oracle'],
                   help='How to set per-class confidence ratio: '
                        'none = use global top_ratio; '
                        'elbow = distance-elbow per class; '
                        'oracle = ground-truth clean ratio '
                        '(requires clean labels).')
    p.add_argument('--no_open_set_filter', action='store_true',
                   help='Disable the open-set noise filtering step.')
    p.add_argument('--open_set_percentile', type=float, default=95.0,
                   help='Distance percentile above which a sample is treated '
                        'as open-set noise.')
    p.add_argument('--fallback_mode', type=str, default='centrality',
                   choices=['centrality', 'largest'],
                   help='When --no_mllm is set, how to pick the representative '
                        "sub-cluster: 'centrality' = cosine sim to noisy-class "
                        "mean (default), 'largest' = the sub-cluster with the "
                        "most samples (the SDCN [Bai et al. 2023] strategy). "
                        "Has no effect when --no_mllm is not set.")
    p.add_argument('--no_cluster_n_samples', type=int, default=None,
                   help='When --no_clustering is set with MLLM enabled, the '
                        'number of samples to draw from the whole noisy class '
                        'for MLLM arbitration. Default = N. Set this to K*N to '
                        'match the total per-class MLLM call budget of full '
                        'TNDC (cost-matched MLLM-only baseline). The MLLM '
                        'judges each sample individually and only the True-'
                        'labelled samples are used to build the prototype.')

    # -- output ----------------------------------------------------------
    p.add_argument('--save_dir', type=str,
                   default='./tndc_outputs',
                   help='Where to write corrected labels JSON + stats JSON.')
    p.add_argument('--tag', type=str, default='',
                   help='Optional tag appended to output filenames '
                        '(e.g. "ablation_no_mllm").')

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
    # Determinism. HDBSCAN itself is deterministic given fixed input.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# Class names (CIFAR-10 / CIFAR-100)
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

# WebVision 1.0 (mini) — first 50 classes of the Google subset.
# These correspond to ILSVRC2012 classes 0–49 in WordNet/synset order.
# Source: imagenet_classes.txt (PyTorch / DivideMix convention).
WEBVISION50_NAMES = [
    "tench", "goldfish", "great white shark", "tiger shark", "hammerhead shark",
    "electric ray", "stingray", "cock", "hen", "ostrich",
    "brambling", "goldfinch", "house finch", "junco", "indigo bunting",
    "robin", "bulbul", "jay", "magpie", "chickadee",
    "water ouzel", "kite", "bald eagle", "vulture", "great grey owl",
    "European fire salamander", "common newt", "eft", "spotted salamander", "axolotl",
    "bullfrog", "tree frog", "tailed frog", "loggerhead turtle", "leatherback turtle",
    "mud turtle", "terrapin", "box turtle", "banded gecko", "common iguana",
    "American chameleon", "whiptail lizard", "agama", "frilled lizard", "alligator lizard",
    "Gila monster", "green lizard", "African chameleon", "Komodo dragon", "African crocodile",
]

CLOTHING1M_NAMES = [
    "T-shirt", "shirt", "knitwear", "chiffon", "sweater",
    "hoodie", "windbreaker", "jacket", "down coat", "suit",
    "shawl", "dress", "vest", "underwear",
]

assert len(WEBVISION50_NAMES) == 50

# Human-readable names for the prompt (replace underscores for nicer English).
def humanize(name: str) -> str:
    return name.replace('_', ' ')


# ============================================================================
# Prompt builder
# ============================================================================
def build_prompt(class_name: str, template: str) -> str:
    """Different prompt variants for sensitivity / robustness study (Reviewer #3)."""
    name = humanize(class_name)
    if template == 'default':
        return (f"Question: This image shows a photo of {name}?\n"
                f"Please answer with only one word: True or False\n\nAnswer:")
    if template == 'strict':
        return (f"Does this image clearly depict a {name}? "
                f"Answer 'True' only if you are confident; otherwise answer 'False'.\n\n"
                f"Answer:")
    if template == 'lenient':
        return (f"Could this image plausibly be a photo of a {name}? "
                f"Answer 'True' or 'False'.\n\nAnswer:")
    if template == 'cot':
        return (f"Briefly describe what you see in this image, then answer whether "
                f"it is a photo of a {name}. End your reply with 'Answer: True' or "
                f"'Answer: False'.")
    raise ValueError(f"Unknown prompt template: {template}")


# ============================================================================
# Global timing / call counters
# ============================================================================
class Counters:
    def __init__(self):
        self.mllm_calls = 0
        self.mllm_time = 0.0
        self.cluster_time = 0.0
        self.reassign_time = 0.0
        self.total_time = 0.0
COUNT = Counters()


# ============================================================================
# MLLM judge (Qwen2.5-VL by default)
# ============================================================================
class MLLMArbiter:
    """Wraps the vision-language model used for cluster arbitration.

    Kept as a class so that we can swap implementations cleanly in the
    CLIP / BLIP-2 / linear-probe variants (see TNDC_mod_labels_clip.py).
    """

    def __init__(self, model_path: str, max_new_tokens: int = 16,
                 prompt_template: str = 'default'):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        print(f"[MLLM] Loading {model_path} ...")
        if not os.path.isdir(model_path):
            raise FileNotFoundError(f'MLLM directory not found: {model_path}. See docs/DOWNLOADS.md.')
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype="auto", device_map="auto", local_files_only=True
        )
        self.max_new_tokens = max_new_tokens
        self.prompt_template = prompt_template
        print(f"[MLLM] Loaded. prompt_template={prompt_template}, "
              f"max_new_tokens={max_new_tokens}\n")

    @torch.no_grad()
    def judge(self, image: Image.Image, class_name: str) -> bool:
        """Returns True iff the MLLM thinks `image` is a `class_name`."""
        global COUNT
        t0 = time.time()
        prompt = build_prompt(class_name, self.prompt_template)
        try:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text], images=[image], padding=True, return_tensors="pt"
            ).to(self.model.device)

            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
            trimmed = [out[len(inp):] for inp, out in
                       zip(inputs.input_ids, generated_ids)]
            output_text = self.processor.batch_decode(
                trimmed, skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0].strip()

            del inputs, generated_ids, trimmed
            return self._parse_yesno(output_text)
        except Exception as e:
            print(f"[MLLM ERROR] class={class_name}: {e}")
            return False
        finally:
            COUNT.mllm_calls += 1
            COUNT.mllm_time += time.time() - t0
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _parse_yesno(text: str) -> bool:
        low = text.lower()
        if "true" in low and "false" not in low:
            return True
        if "false" in low and "true" not in low:
            return False
        first = low.split()[0] if low.split() else ""
        if first in ("true", "yes", "1"):
            return True
        if first in ("false", "no", "0"):
            return False
        return False  # default conservative


# ============================================================================
# Functional 1: NDC analysis (statistics only, no MLLM)
# ============================================================================
def analyze_noise_class_accuracy(clean_labels, noise_labels, num_classes):
    """For each noisy class c, compute fraction of samples whose true label == c.
    A class with low ratio is a candidate Noise-Dominant Class (NDC).

    If `clean_labels` is None (e.g. WebVision train set), we report only
    per-class sample counts and skip the clean-ratio statistic.
    """
    print("===== NDC analysis (per noisy-class clean ratio) =====")
    noise_np = noise_labels.cpu().numpy()
    if clean_labels is None:
        print("  [info] no ground-truth clean labels available "
              "(real-noise dataset); reporting class sizes only.")
        out = {}
        from collections import Counter
        sizes = Counter(int(x) for x in noise_np)
        for c in range(num_classes):
            out[c] = {'total': sizes.get(c, 0), 'correct': None,
                      'clean_ratio': None}
            print(f"  class {c:3d}: {sizes.get(c, 0):5d} samples")
        print()
        return out

    clean_np = clean_labels.cpu().numpy()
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
# Functional 2: per-class clustering + (optional) MLLM arbitration
# ============================================================================
def is_representative_by_mllm(arbiter: MLLMArbiter,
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

    ratio = true_count / n if n > 0 else 0.0
    if verbose and clean_labels_np is not None:
        actual_correct = sum(1 for i in sampled if clean_labels_np[i] == noisy_label_idx)
        print(f"  class {noisy_label_idx} ({class_name}): "
              f"MLLM-True ratio={ratio:.2f}, actual clean ratio={actual_correct/n:.2f}")
    elif verbose:
        print(f"  class {noisy_label_idx} ({class_name}): "
              f"MLLM-True ratio={ratio:.2f}")
    return ratio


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


def representative_by_smallloss(features_np: np.ndarray,
                                cluster_global_indices: list,
                                noisy_label_idx: int,
                                centroid_provider=None,
                                mode: str = 'centrality',
                                cluster_size_normalizer: int = 1) -> float:
    """Fallback used when --no_mllm is set.

    Two heuristics for picking representative sub-clusters without an MLLM:
      - 'centrality': cosine similarity between the sub-cluster mean and the
        noisy-class mean (default; the sub-cluster closest to the class mean
        is preferred).
      - 'largest':    return a score proportional to the sub-cluster size,
        so that the largest sub-clusters pass the threshold. This corresponds
        to the SDCN [Bai et al. 2023] strategy.

    For both modes we return a pseudo-ratio in [0, 1] so that the same
    --threshold logic applies downstream.
    """
    if len(cluster_global_indices) == 0:
        return 0.0

    if mode == 'largest':
        # Normalize by the largest sub-cluster size in this class so that
        # exactly the K largest sub-clusters get a score near 1.
        if cluster_size_normalizer <= 0:
            return 1.0
        return float(min(1.0, len(cluster_global_indices) / cluster_size_normalizer))

    # Default: centrality
    cluster_mean = features_np[cluster_global_indices].mean(axis=0)
    if centroid_provider is None:
        return 1.0  # no info → accept
    class_mean = centroid_provider
    a = cluster_mean / (np.linalg.norm(cluster_mean) + 1e-8)
    b = class_mean / (np.linalg.norm(class_mean) + 1e-8)
    return float(max(0.0, np.dot(a, b)))


def hdbscan_cluster_analysis(features: torch.Tensor,
                             noise_labels: torch.Tensor,
                             clean_labels: torch.Tensor,
                             class_names: list,
                             image_paths: list,
                             arbiter: MLLMArbiter,
                             args,
                             rng: np.random.Generator) -> tuple:
    """For each noisy class, run HDBSCAN, then either MLLM-arbitrate the
    top-K largest sub-clusters or fall back to small-loss heuristic.
    Honours --no_clustering and --no_mllm.
    """
    global COUNT
    t_start = time.time()

    print("===== HDBSCAN + MLLM arbitration =====")
    print(f"  no_clustering={args.no_clustering}, no_mllm={args.no_mllm}, "
          f"K={args.K}, N={args.N}, threshold={args.threshold}, "
          f"min_cluster_size={args.min_cluster_size}, metric={args.cluster_metric}")

    noise_np = noise_labels.cpu().numpy()
    clean_np = clean_labels.cpu().numpy() if clean_labels is not None else None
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

        # --- branch 1: too few samples → use whole class ----------------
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

        # --- branch 2: ablation --no_clustering -------------------------
        if args.no_clustering:
            # Treat the entire noisy class as a single bag of samples.
            if not args.no_mllm:
                # Sample-level MLLM filtering (matches per-class call budget
                # of full TNDC when --no_cluster_n_samples = K * N).
                #
                # Sample n_for_mllm representatives from the entire class,
                # ask the MLLM about each one individually, and KEEP exactly
                # those judged True as the prototype basis. This gives the
                # MLLM the same total budget as full TNDC but lets it filter
                # at the sample level rather than the sub-cluster level.
                n_for_mllm = args.no_cluster_n_samples if args.no_cluster_n_samples is not None else args.N
                n_for_mllm = min(n_for_mllm, len(sample_indices))
                sampled = rng.choice(
                    sample_indices, size=n_for_mllm, replace=False
                ).tolist()
                class_name = class_names[noisy_label]
                true_samples = []
                for idx in sampled:
                    try:
                        img = Image.open(image_paths[idx]).convert("RGB")
                        if arbiter.judge(img, class_name):
                            true_samples.append(int(idx))
                    except Exception as e:
                        continue
                checked = n_for_mllm
                qualified_all = true_samples
                # In this mode we still call it 1 "cluster" (the bag of
                # MLLM-True samples) for stat-keeping purposes, but only if
                # we kept any.
                n_qualified_clusters = 1 if len(true_samples) > 0 else 0
            else:
                # no clustering AND no mllm → degenerates to "use all"
                qualified_all = list(sample_indices)
                n_qualified_clusters = 1
        else:
            # --- branch 3: normal HDBSCAN flow --------------------------
            class_features = feats_np[sample_indices]
            cluster_labels = _cluster_one_class(class_features, args)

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

            class_mean_for_fallback = class_features.mean(axis=0)
            # For 'largest' fallback mode: normalize sub-cluster size by the
            # biggest sub-cluster of this class. The biggest gets score 1.0.
            largest_cluster_size = counts[top_cluster_ids[0]]

            for cid in top_cluster_ids:
                in_class_idx = np.where(cluster_labels == cid)[0]
                global_idx = [sample_indices[i] for i in in_class_idx]
                if len(global_idx) == 0:
                    continue

                if args.no_mllm:
                    # small-loss / centrality / largest fallback
                    ratio = representative_by_smallloss(
                        feats_np, global_idx, noisy_label,
                        centroid_provider=class_mean_for_fallback,
                        mode=args.fallback_mode,
                        cluster_size_normalizer=largest_cluster_size,
                    )
                else:
                    ratio = is_representative_by_mllm(
                        arbiter, global_idx, noisy_label, clean_np,
                        image_paths, class_names,
                        n_sample=args.N, threshold=args.threshold, rng=rng,
                    )
                    checked += min(args.N, len(global_idx))

                if ratio >= args.threshold:
                    qualified_all.extend(global_idx)
                    n_qualified_clusters += 1

        # --- finalize ----------------------------------------------------
        if qualified_all:
            if len(qualified_all) > args.min_representative_samples:
                qualified_all = rng.choice(
                    qualified_all,
                    size=args.min_representative_samples,
                    replace=False,
                ).tolist()
        else:
            qualified_all = list(sample_indices)  # conservative fallback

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
    print(f"  total MLLM-checked samples = {sum(checked_per_class.values())}\n")
    return cluster_stats, checked_per_class, rep_per_class


# ============================================================================
# Functional 3: prototype construction + label re-assignment
# ============================================================================
def reassign_labels_by_centroid(features: torch.Tensor,
                                noise_labels: torch.Tensor,
                                clean_labels: torch.Tensor,
                                rep_per_class: dict,
                                args,
                                device: torch.device) -> tuple:
    global COUNT
    t_start = time.time()

    noise_np = noise_labels.cpu().numpy()
    feats_np = features.cpu().numpy()
    N = feats_np.shape[0]

    new_labels_np = noise_np.copy()

    # ---- 1. build prototypes -----------------------------------------
    label_to_indices = defaultdict(list)
    for i, lbl in enumerate(noise_np):
        label_to_indices[int(lbl)].append(i)

    centroids = {}
    rep_count = {}
    for c, indices in label_to_indices.items():
        if args.no_balanced_proto:
            # Plain mean over the entire (noisy) class — ablation baseline.
            centroids[c] = feats_np[indices].mean(axis=0)
            rep_count[c] = len(indices)
        else:
            rep = rep_per_class.get(c, indices)
            if len(rep) == 0:
                rep = indices
            centroids[c] = feats_np[rep].mean(axis=0)
            rep_count[c] = len(rep)

    # ---- 2. distance to centroids (correlation, on GPU) --------------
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
    distances = 1.0 - cos_sim                       # correlation distance
    min_dist, best_idx = distances.min(dim=1)
    min_dist_np = min_dist.cpu().numpy()
    best_idx_np = best_idx.cpu().numpy()

    sample_dist = [
        (i, cls_map[int(best_idx_np[i])], float(min_dist_np[i])) for i in range(N)
    ]

    # ---- 3. confidence-aware correction ------------------------------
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
    elbow_plot_data = {}   # <--- 新增：用于存放画图数据
    for pred_cls, items in pred_groups.items():
        items.sort(key=lambda x: x[1])
        n_items = len(items)
        if pca_mode == 'none':
            n_keep = max(1, int(n_items * top_ratio))
            _alpha_per_class[pred_cls] = top_ratio
        elif pca_mode == 'elbow':
            distances_sorted = [float(d) for _, d in items] # 转为 float 确保 JSON 兼容
            n_keep = int(_per_class_alpha_elbow(distances_sorted))
            _alpha_per_class[pred_cls] = n_keep / max(n_items, 1)
            
            # --- 新增：记录该类的距离曲线和算法算出的拐点 ---
            elbow_plot_data[str(pred_cls)] = {
                "distances": distances_sorted,
                "n_keep": n_keep
            }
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

    # ---- 4. open-set noise filter ------------------------------------
    open_set_mask = np.zeros(N, dtype=bool)
    if not args.no_open_set_filter:
        cutoff = np.percentile(min_dist_np, args.open_set_percentile)
        open_set_mask = min_dist_np > cutoff
        # Mark open-set samples by leaving label unchanged AND flagging.
        # (Downstream baselines can choose to drop them; here we only record.)
        # We do NOT overwrite new_labels for these, to avoid distorting eval.

    # ---- 5. metrics --------------------------------------------------
    if clean_labels is not None:
        clean_np = clean_labels.cpu().numpy()
        overall_correct = int(np.sum(new_labels_np == clean_np))
        overall_acc = overall_correct / N
        orig_correct = int(np.sum(noise_np == clean_np))
        orig_acc = orig_correct / N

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
    else:
        # No ground-truth available (real-noise dataset). Report only the
        # *change* introduced by TNDC; the actual accuracy is unknowable here.
        orig_acc = None
        overall_acc = None
        per_class_acc = {}
        n_changed = int(np.sum(new_labels_np != noise_np))
        print(f"  labels changed by TNDC      : {n_changed} / {N} "
              f"({100*n_changed/N:.2f}%)")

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
        'n_labels_changed': int(np.sum(new_labels_np != noise_np)),
        'elbow_plot_data': elbow_plot_data,  # <--- 新增这一行
    }
    return results, new_labels_np, open_set_mask


# ============================================================================
# I/O
# ============================================================================
def _load_webvision_filelist(webvision_root: str, num_class: int):
    """Read mini-WebVision's train file list.

    WebVision distributes a labelled list at `info/train_filelist_google.txt`
    where each line is `<relative_path> <class_id>`. We keep only entries with
    class_id < num_class (i.e. the first `num_class` classes — the standard
    "mini-WebVision" subset of 50 classes).

    Returns:
        image_paths (list[str]):  absolute paths, in file order
        labels      (list[int]):  noisy labels, in file order (== noise_label)
    """
    list_path = os.path.join(webvision_root, 'info', 'train_filelist_google.txt')
    if not os.path.isfile(list_path):
        raise FileNotFoundError(
            f"WebVision train list not found: {list_path}\n"
            f"Make sure --image_dir points to the WebVision root, e.g.\n"
            f"  --image_dir /your/path/dataset/others"
        )
    image_paths, labels = [], []
    with open(list_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rel_path, target = parts[0], int(parts[1])
            if target < num_class:
                image_paths.append(os.path.join(webvision_root, rel_path))
                labels.append(target)
    return image_paths, labels


def load_features_and_labels(args, device):
    """Returns (features, noise_label, clean_label_or_None,
                 num_class, class_names, image_paths_or_None).

    For WebVision, image_paths is returned here because it needs to stay
    aligned with the noise_label ordering — `discover_image_paths` is then a
    no-op for that branch.
    """
    image_paths_aligned = None  # only set for webvision

    if args.dataset_name in ('cifar10', 'cifar100'):
        from dataloader import dataloader_cifar as dataloader

        dataset_path_map = {
            'cifar10':  './datasets/cifar-10-batches-py',
            'cifar100': './datasets/cifar-100-python',
        }
        loader = dataloader.cifar_dataloader(
            args.dataset_name,
            noise_mode=args.noise_mode,
            noise_ratio=args.noise_ratio,
            batch_size=64, num_workers=8,
            root_dir=args.data_root or dataset_path_map[args.dataset_name],
            noise_file=args.noise_file,
            model='dino',
        )
        train_loader = loader.run('train')
        noise_label = torch.tensor(train_loader.dataset.noise_label).to(device)
        clean_label = torch.tensor(train_loader.dataset.clean_label).to(device)
        num_class = 10 if args.dataset_name == 'cifar10' else 100
        class_names = CIFAR10_NAMES if args.dataset_name == 'cifar10' else CIFAR100_NAMES

    elif args.dataset_name == 'webvision_mini':
        if args.image_dir is None:
            raise ValueError(
                "For webvision_mini you must pass --image_dir <WebVision root> "
                "(the directory containing google/, info/, val_images_256/...)."
            )
        num_class = args.webvision_num_class
        if num_class > 50:
            print(f"[WARN] webvision_num_class={num_class}; "
                  f"only the first 50 class names are hard-coded. Extend "
                  f"WEBVISION50_NAMES if you need more.")
        class_names = WEBVISION50_NAMES[:num_class]

        image_paths_aligned, labels = _load_webvision_filelist(
            args.image_dir, num_class
        )
        noise_label = torch.tensor(labels, dtype=torch.long).to(device)
        clean_label = None  # mini-WebVision train has no ground-truth clean labels
        print(f"[data] webvision_mini: {len(labels)} images, "
              f"{num_class} classes (no clean labels available)")


    elif args.dataset_name == 'clothing1m':
        # Clothing1M is loaded directly from the precomputed feature .pth file
        # (which carries features + image_paths + noisy_labels in the same
        # 64K class-balanced order as DivideMix's dataloader_clothing1M).
        # Note: we read image_paths and noisy_labels here; the actual feature
        # tensor is loaded by the standard post-branch loader below using the
        # same .pth file.
        _cloth_feat_path = (args.feature_dir
                            or './saved_features/clothing1m_features_no_aug.pth')
        if not os.path.isfile(_cloth_feat_path):
            raise FileNotFoundError(
                f"Feature file not found: {_cloth_feat_path}\n"
                f"Run extract_clothing1m_features.py first."
            )
        _cloth_meta = torch.load(_cloth_feat_path, map_location='cpu')
        if 'image_paths' not in _cloth_meta or 'noisy_labels' not in _cloth_meta:
            raise RuntimeError(
                "Clothing1M feature file must contain 'image_paths' and "
                "'noisy_labels'. Re-extract with the latest "
                "extract_clothing1m_features.py."
            )
        image_paths_aligned = list(_cloth_meta['image_paths'])
        if args.image_dir:
            from artifact_paths import rebase_clothing_paths
            image_paths_aligned = rebase_clothing_paths(image_paths_aligned, args.image_dir, args.cached_image_root)
        noise_label = _cloth_meta['noisy_labels'].to(device).long()
        del _cloth_meta  # free memory; standard loader below re-reads features
        clean_label = None  # Clothing1M training set has no per-sample clean labels
        num_class = 14
        class_names = CLOTHING1M_NAMES
        print(f"[data] clothing1m: {len(image_paths_aligned)} images, "
              f"{num_class} classes (no clean labels available)")

    else:
        raise NotImplementedError(args.dataset_name)

    # ---- features ----
    feature_dir = (args.feature_dir
                   or f'./saved_features/{args.dataset_name}_features_no_aug.pth')
    if not os.path.isfile(feature_dir):
        raise FileNotFoundError(
            f"Feature file not found: {feature_dir}\n"
            f"Run extract_features.py for this dataset first, or pass "
            f"--feature_dir explicitly."
        )
    ckpt = torch.load(feature_dir, map_location=device)
    features = ckpt['features'].to(device)
    if features.shape[0] != noise_label.shape[0]:
        raise RuntimeError(
            f"Feature/label length mismatch: features={features.shape[0]}, "
            f"labels={noise_label.shape[0]}. Did the dataloader and feature "
            f"extractor see the same file list in the same order?"
        )
    if 'labels' in ckpt and clean_label is not None:
        if not torch.equal(torch.as_tensor(ckpt['labels']).cpu().long(), clean_label.cpu().long()):
            raise RuntimeError('Feature labels do not match CIFAR training order. Use train-split features.')
    print(f"[data] features={tuple(features.shape)}, "
          f"noisy={tuple(noise_label.shape)}, classes={num_class}")
    return features, noise_label, clean_label, num_class, class_names, image_paths_aligned


def discover_image_paths(args, preloaded=None):
    """Return list of training image paths aligned with noise_label index.

    For webvision_mini, paths are already loaded by load_features_and_labels
    (because they ARE the source of the labels); we just pass them through.
    For CIFAR, we expect images to have been pre-extracted to
    ./datasets/{dataset}_images/train/{idx}.png with a strictly numeric
    filename so that sorting recovers the dataloader order.
    """
    if preloaded is not None:
        return preloaded

    image_dir = (args.image_dir
                 or f'./datasets/{args.dataset_name}_images/train')
    if not os.path.isdir(image_dir):
        print(f"[WARN] image dir not found: {image_dir}")
        return []
    from artifact_paths import cifar_image_paths
    paths = cifar_image_paths(image_dir)
    print(f"[data] found {len(paths)} images in {image_dir}")
    return paths


def save_outputs(args, new_labels_np, open_set_mask, results, cluster_stats,
                 ndc_stats):
    os.makedirs(args.save_dir, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    base = (f"{args.dataset_name}_{args.noise_mode}_{args.noise_ratio}"
            f"_seed{args.seed}{suffix}")

    # 1) the corrected label file consumed by downstream baselines
    label_file = os.path.join(args.save_dir, f"dino_mod_labels_{base}.json")
    with open(label_file, 'w') as f:
        json.dump([int(x) for x in new_labels_np], f)
    print(f"[save] corrected labels → {label_file}")

    # 2) open-set mask (boolean, same length as labels)
    open_file = os.path.join(args.save_dir, f"open_set_mask_{base}.json")
    with open(open_file, 'w') as f:
        json.dump([bool(x) for x in open_set_mask], f)
    print(f"[save] open-set mask    → {open_file}")

    # 3) full stats blob for paper tables
    stats_file = os.path.join(args.save_dir, f"stats_{base}.json")
    blob = {
        'args': vars(args),
        'timing': {
            'mllm_calls':   COUNT.mllm_calls,
            'mllm_seconds': COUNT.mllm_time,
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

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"[env] device={device}, seed={args.seed}\n")

    t0 = time.time()

    # 1. data + features
    features, noise_label, clean_label, num_class, class_names, \
        image_paths_aligned = load_features_and_labels(args, device)
    image_paths = discover_image_paths(args, preloaded=image_paths_aligned)

    # 2. NDC analysis (always run — also serves as the "phenomenon" stat)
    ndc_stats = analyze_noise_class_accuracy(clean_label, noise_label, num_class)

    # 3. arbiter (skip loading the heavy MLLM if we won't use it)
    arbiter = None
    if not args.no_mllm:
        if len(image_paths) != len(noise_label):
            raise RuntimeError('Image count must match feature/label count exactly.')
        if len(image_paths) == 0:
            raise RuntimeError("MLLM enabled but no images found. "
                               "Pass --image_dir or use --no_mllm.")
        arbiter = MLLMArbiter(args.mllm_path,
                              max_new_tokens=args.mllm_max_new_tokens,
                              prompt_template=args.prompt_template)

    # 4. clustering + arbitration
    cluster_stats, _, rep_per_class = hdbscan_cluster_analysis(
        features, noise_label, clean_label,
        class_names, image_paths, arbiter, args, rng,
    )

    # 5. prototype + correction
    results, new_labels_np, open_set_mask = reassign_labels_by_centroid(
        features, noise_label, clean_label,
        rep_per_class, args, device,
    )

    COUNT.total_time = time.time() - t0
    print(f"\n[time] MLLM     : {COUNT.mllm_time:7.1f}s   "
          f"({COUNT.mllm_calls} calls)")
    print(f"[time] cluster  : {COUNT.cluster_time:7.1f}s")
    print(f"[time] reassign : {COUNT.reassign_time:7.1f}s")
    print(f"[time] TOTAL    : {COUNT.total_time:7.1f}s")

    # 6. dump
    save_outputs(args, new_labels_np, open_set_mask,
                 results, cluster_stats, ndc_stats)


if __name__ == "__main__":
    main()
