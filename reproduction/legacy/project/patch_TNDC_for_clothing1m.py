"""
Patch TNDC_mod_labels_mllm.py to add Clothing1M support.

This script edits TNDC_mod_labels_mllm.py in place. It is idempotent: if the
patch has already been applied, re-running this script is a no-op.

Changes:
  1. dataset_name choices: add 'clothing1m'.
  2. load_features_and_labels: add a 'clothing1m' branch that reads the .pth
     produced by extract_clothing1m_features.py (which contains features +
     image_paths + noisy_labels) and returns image_paths_aligned correctly.
  3. CLOTHING1M_NAMES: new constant with 14 English class names.

Usage:
    python patch_TNDC_for_clothing1m.py /path/to/TNDC_mod_labels_mllm.py

Run from anywhere; pass the absolute path to the file.
"""

import argparse
import os
import re
import sys


CLOTHING1M_NAMES_BLOCK = '''
CLOTHING1M_NAMES = [
    "T-shirt", "shirt", "knitwear", "chiffon", "sweater",
    "hoodie", "windbreaker", "jacket", "down coat", "suit",
    "shawl", "dress", "vest", "underwear",
]
'''.strip()


def patch_dataset_choices(text: str) -> str:
    """Add 'clothing1m' to the --dataset_name choices argument."""
    pattern = re.compile(
        r"(p\.add_argument\(\s*'--dataset_name'.*?choices=\[)([^\]]*)(\])",
        re.DOTALL,
    )
    m = pattern.search(text)
    if not m:
        raise RuntimeError("Could not find --dataset_name choices.")
    choices = m.group(2)
    if "'clothing1m'" in choices:
        print("  [skip] dataset_name already includes 'clothing1m'.")
        return text
    new_choices = choices.rstrip().rstrip(',') + ", 'clothing1m'"
    new_text = text[:m.start(2)] + new_choices + text[m.end(2):]
    print("  [done] added 'clothing1m' to dataset_name choices.")
    return new_text


def patch_class_names_block(text: str) -> str:
    """Insert CLOTHING1M_NAMES right after WEBVISION50_NAMES."""
    if "CLOTHING1M_NAMES" in text:
        print("  [skip] CLOTHING1M_NAMES already defined.")
        return text
    pattern = re.compile(r"(WEBVISION50_NAMES\s*=\s*\[[^\]]*\])", re.DOTALL)
    m = pattern.search(text)
    if not m:
        raise RuntimeError("Could not find WEBVISION50_NAMES anchor.")
    insertion = "\n\n" + CLOTHING1M_NAMES_BLOCK + "\n"
    new_text = text[:m.end(1)] + insertion + text[m.end(1):]
    print("  [done] inserted CLOTHING1M_NAMES block.")
    return new_text


def patch_load_function(text: str) -> str:
    """Add the elif clothing1m branch to load_features_and_labels.

    We splice it in just before the `else: raise NotImplementedError(...)`
    line so that the existing CIFAR / WebVision branches are untouched.
    """
    if "args.dataset_name == 'clothing1m'" in text:
        print("  [skip] clothing1m branch already in load_features_and_labels.")
        return text

    branch = '''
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
                f"Feature file not found: {_cloth_feat_path}\\n"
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
        noise_label = _cloth_meta['noisy_labels'].to(device).long()
        del _cloth_meta  # free memory; standard loader below re-reads features
        clean_label = None  # Clothing1M training set has no per-sample clean labels
        num_class = 14
        class_names = CLOTHING1M_NAMES
        print(f"[data] clothing1m: {len(image_paths_aligned)} images, "
              f"{num_class} classes (no clean labels available)")

'''
    pattern = re.compile(
        r"(\n)(    else:\s*\n\s*raise NotImplementedError\(args\.dataset_name\)\s*\n)",
    )
    m = pattern.search(text)
    if not m:
        raise RuntimeError("Could not find the `else: raise NotImplementedError` "
                           "anchor in load_features_and_labels.")
    new_text = text[:m.end(1)] + branch + text[m.end(1):]
    print("  [done] added clothing1m branch to load_features_and_labels.")
    return new_text


def patch_feature_loader_for_clothing1m(text: str) -> str:
    """The existing post-branch loader does:
        ckpt = torch.load(feature_dir, ...)
        features = ckpt['features']...
    For clothing1m we already loaded the ckpt inside the branch above, so the
    follow-up loader needs to be made aware. The cleanest fix is to skip the
    re-load when feature_dir was already consumed for clothing1m. We do this
    by setting a sentinel `_features_preloaded` in the branch and checking it
    after.

    Simpler approach: keep the existing post-branch loader as-is, and just
    arrange for clothing1m to NOT preload features inside the branch — let
    the standard post-branch path read them from the same .pth. The standard
    path uses ckpt['features'] which is exactly what our .pth contains, so
    this just works without further patching."""
    print("  [info] post-branch feature loader is reused as-is "
          "(.pth schema is compatible).")
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path', type=str, help='Path to TNDC_mod_labels_mllm.py')
    args = p.parse_args()

    if not os.path.isfile(args.path):
        print(f"[!!] file not found: {args.path}")
        sys.exit(1)

    # Backup
    backup = args.path + '.bak_clothing1m'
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
    text = patch_dataset_choices(text)
    text = patch_class_names_block(text)
    text = patch_load_function(text)
    text = patch_feature_loader_for_clothing1m(text)

    if text != src:
        with open(args.path, 'w') as f:
            f.write(text)
        print(f"\n[done] patched {args.path}")
    else:
        print(f"\n[done] file already up to date — no changes written.")


if __name__ == '__main__':
    main()
