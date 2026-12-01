"""Portable, order-preserving paths for archived feature bundles."""
from pathlib import Path, PurePosixPath


def clothing_image_path(root, key):
    """Support the official root/images tree and the historical flattened tree."""
    root = Path(root)
    key = str(key).replace(chr(92), '/').lstrip('/')
    direct = root / key
    flattened = root / key[7:] if key.startswith('images/') else root / 'images' / key
    if direct.is_file():
        return str(direct)
    if flattened.is_file():
        return str(flattened)
    raise FileNotFoundError(f'Clothing1M image not found: {direct} or {flattened}')


def rebase_clothing_paths(paths, root, old_root=None):
    """Rebase without changing row order; never guess from nonunique basenames."""
    result = []
    for old in paths:
        original = PurePosixPath(str(old).replace(chr(92), '/'))
        if old_root is not None:
            relative = original.relative_to(PurePosixPath(str(old_root).replace(chr(92), '/')))
        elif 'images' in original.parts:
            relative = PurePosixPath(*original.parts[original.parts.index('images'):])
        else:
            raise ValueError('Archived path has no images/ component. Pass --cached_image_root with its original dataset root.')
        result.append(clothing_image_path(root, relative))
    return result


def cifar_image_paths(image_dir):
    """Resolve exactly one image for each CIFAR row, in numeric index order."""
    paths = [p for p in Path(image_dir).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg')]
    if any(not p.stem.isdecimal() for p in paths):
        raise ValueError('CIFAR images must have numeric row-index filenames; use extract_cifar_images.py.')
    paths.sort(key=lambda p: int(p.stem))
    if [int(p.stem) for p in paths] != list(range(len(paths))):
        raise ValueError('CIFAR image indices must be unique and contiguous from zero.')
    return [str(p) for p in paths]
