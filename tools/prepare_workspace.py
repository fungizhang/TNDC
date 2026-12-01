"""Create a relocated Linux reproduction workspace without editing archived sources."""
import argparse
import json
import shutil
import sys
import hashlib
import importlib
import os
import subprocess
from pathlib import Path


GROUPS = ('project', 'revision', 'r3', 'noise', 'noise_cache')
TEXT_SUFFIXES = {'.py', '.sh', '.json', '.jsonl', '.csv', '.txt', '.yaml', '.yml'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rebase_path_values(value, replace):
    """Return a new container, preserving order and tensor objects."""
    if isinstance(value, str):
        relocated = replace(value)
        # Old Clothing1M caches used a flat layout. Prefer the exact mapped
        # file, then the official images/ tree, and never guess a basename.
        path = Path(relocated)
        if 'clothing1M' in path.parts and not path.exists():
            i = path.parts.index('clothing1M')
            if len(path.parts) > i + 1 and path.parts[i + 1] != 'images':
                candidate = Path(*path.parts[:i + 1], 'images', *path.parts[i + 1:])
                if candidate.is_file():
                    relocated = str(candidate).replace(chr(92), '/')
        return relocated, int(relocated != value)
    if isinstance(value, dict):
        result, count = {}, 0
        for key, item in value.items():
            result[key], n = rebase_path_values(item, replace)
            count += n
        return result, count
    if isinstance(value, (list, tuple)):
        result, count = [], 0
        for item in value:
            v, n = rebase_path_values(item, replace)
            result.append(v)
            count += n
        return (tuple(result) if isinstance(value, tuple) else result), count
    return value, 0


def rebase_feature_bundle(path, replace, torch):
    """Opt-in deserialization of a trusted feature bundle, always on CPU."""
    before = sha256(path)
    bundle = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(bundle, dict) or not torch.is_tensor(bundle.get('features')) or bundle['features'].ndim != 2:
        return {'file': str(path), 'status': 'skipped_not_feature_bundle', 'original_sha256': before}
    relocated, count = rebase_path_values(bundle, replace)
    if not count:
        return {'file': str(path), 'status': 'unchanged', 'original_sha256': before, 'transformed_sha256': before}
    # Reuse the actual feature tensor object; only strings/containers change.
    assert relocated['features'] is bundle['features']
    temporary = path.with_name(path.name + '.relocating')
    torch.save(relocated, temporary)
    os.replace(temporary, path)
    return {'file': str(path), 'status': 'rebased', 'changed_strings': count,
            'original_sha256': before, 'transformed_sha256': sha256(path),
            'feature_shape': list(bundle['features'].shape)}


def create_revision_alias(out, revision):
    """Use a real nested revision directory so ROOT.parent remains project."""
    alias = out / 'revision'
    if not revision.is_relative_to(out) or not alias.is_relative_to(out):
        raise ValueError('Revision alias must stay in the new workspace')
    try:
        alias.symlink_to(revision, target_is_directory=True)
        kind = 'symlink'
    except OSError:
        if os.name != 'nt':
            raise
        # Junction creation does not require Windows developer mode/admin.
        quote = lambda x: "'" + str(x).replace("'", "''") + "'"
        script = 'New-Item -ItemType Junction -Path ' + quote(alias) + ' -Target ' + quote(revision) + ' | Out-Null'
        subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script], check=True)
        kind = 'junction'
    if alias.resolve() != revision.resolve():
        raise RuntimeError('Revision alias target verification failed')
    return {'path': str(alias), 'target': str(revision), 'kind': kind}


def prepare_workspace(repo, artifacts, data_root, models_root, output, rebase_feature_paths=False):
    repo, artifacts = Path(repo).resolve(), Path(artifacts).resolve()
    src = repo / 'reproduction' / 'legacy'
    out = Path(output).resolve()
    if out.exists():
        raise ValueError('Use a new output directory; existing runs are never overwritten.')
    if not src.is_dir():
        raise FileNotFoundError('Missing reproduction/legacy sources.')
    if not artifacts.is_dir():
        raise FileNotFoundError('Missing artifacts directory.')
    if out.is_relative_to(src) or out.is_relative_to(artifacts):
        raise ValueError('Output must be outside the source and artifact trees.')
    if not any((src / g).is_dir() or (artifacts / g).is_dir() for g in GROUPS):
        raise ValueError('No recognized source/artifact groups found. Select the extracted archive root.')
    torch = importlib.import_module('torch') if rebase_feature_paths else None
    out.mkdir(parents=True)
    revision = out / 'project' / 'revision4_20261013'
    for group in GROUPS:
        for root in (src, artifacts):
            d = root / group
            if d.exists():
                shutil.copytree(d, revision if group == 'revision' else out / group, dirs_exist_ok=True)
    data = Path(data_root).resolve().as_posix()
    models = Path(models_root).resolve().as_posix()
    mapping = {
        '/home/zfj/projects/paper1/TNDC-main/revision4_20261013': revision.as_posix(),
        '/home/zfj/NewEra/ExpResults/NLL_IDN9_20261019': (revision / 'r12_r13_20261106' / 'input_manifests').as_posix(),
        '/home/zfj/NewEra/ExpResults/TNDC_R3': (out / 'r3').as_posix(),
        '/home/zfj/projects/paper1/TNDC-main': (out / 'project').as_posix(),
        '/home/zfj/NewEra/Projects/TNDC-main': (out / 'project').as_posix(),
        '/mnt/zfj/NewEra/Projects/TNDC-main': (out / 'project').as_posix(),
        '/home/zfj/dataset/dino_mod': (out / 'noise').as_posix(),
        '/home/zfj/NewEra/Datasets': data,
        '/mnt/zfj/NewEra/Datasets': data,
        '/home/zfj/dataset': data,
        '/mnt/zfj/dataset/models': models,
        '/home/zfj/dataset/models': models,
        '/mnt/zfj/dataset': data,
        '/home/zfj/projects/dinov2-main': (repo / 'third_party' / 'dinov2').as_posix(),
        '/mnt/zfj/projects/dinov2-main': (repo / 'third_party' / 'dinov2').as_posix(),
        '/home/zfj/NewEra/Models': models,
        '/mnt/zfj/NewEra/Models': models,
        '/home/zfj/models': models,
        '/home/zfj/.cache/torch/hub/checkpoints': (Path(models) / 'torchvision').as_posix(),
        '/home/zfj/env/dld/bin/python': sys.executable.replace(chr(92), '/'),
    }
    # Replace original prefixes once, longest first. A destination containing an
    # old prefix must not itself be rewritten during a later replacement.
    import re
    pattern = re.compile('|'.join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))
    replace = lambda text: pattern.sub(lambda m: mapping[m.group(0)], text)
    changed = []
    text_integrity = []
    for p in out.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            original = p.read_text(encoding='utf8')
        except (UnicodeError, OSError):
            continue
        if p.suffix.lower() == '.json':
            try:
                parsed = json.loads(original)
                updated, count = rebase_path_values(parsed, replace)
                relocated = json.dumps(updated, ensure_ascii=False, indent=2) if count else original
            except json.JSONDecodeError:
                relocated = replace(original)
        else:
            relocated = replace(original)
        if relocated != original:
            before = sha256(p)
            p.write_text(relocated, encoding='utf8')
            text_integrity.append({'file':str(p.relative_to(out)), 'original_sha256':before, 'transformed_sha256':sha256(p)})
            changed.append(str(p.relative_to(out)))
    feature_integrity = []
    if rebase_feature_paths:
        for p in out.rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.pth', '.pt'} and 'feature' in p.name.lower():
                item = rebase_feature_bundle(p, replace, torch)
                item['file'] = str(p.relative_to(out))
                feature_integrity.append(item)
    overlays = []
    guard_source = repo / 'tools' / 'runtime_gpu_guard.py'
    if guard_source.is_file() and (revision / 'scripts').is_dir():
        for name in ('experiment_gpu.py', 'gpu_guard.py'):
            destination = revision / 'scripts' / name
            original_hash = sha256(destination) if destination.exists() else None
            shutil.copy2(guard_source, destination)
            overlays.append({'file':str(destination.relative_to(out)), 'purpose':'portable resource guard; no algorithm change', 'original_sha256':original_hash, 'transformed_sha256':sha256(destination)})
    for relative in ('dld_clothing_pair80_20261111/dld_pair.py', 'noisecluster_end_to_end_20261109/train_pair.py', 'components_downstream_20261109/train.py'):
        destination = revision / relative
        if not destination.is_file():
            continue
        original = destination.read_text(encoding='utf8')
        relocated = original.replace("user=='zfj'", "user==__import__('pwd').getpwuid(os.getuid()).pw_name").replace("owner=='zfj'", "owner==__import__('pwd').getpwuid(os.getuid()).pw_name")
        if relocated != original:
            before = sha256(destination)
            destination.write_text(relocated, encoding='utf8')
            overlays.append({'file':str(destination.relative_to(out)), 'purpose':'inline resource checks use current user', 'original_sha256':before, 'transformed_sha256':sha256(destination)})
    alias = create_revision_alias(out, revision) if revision.is_dir() else None
    report = {
        'output': str(out), 'mapping': mapping, 'changed_text_files': changed,
        'revision_directory': str(revision), 'revision_alias': alias,
        'text_integrity': text_integrity, 'feature_integrity': feature_integrity,
        'feature_paths_rebased': rebase_feature_paths,
        'runtime_overlays': overlays,
        'notes': [
            'Run experiment entry points, not historical scheduling/controllers.',
            'With --rebase-feature-paths, trusted *.pth/*.pt files containing feature in their filename are checked for a 2-D features tensor and their path strings are relocated on CPU; checkpoints are not selected. The archive is unchanged.',
            'Copy noise_cache/<dataset>/noise_file into the corresponding downloaded CIFAR folder, or pass an exact --noise_file to the portable correction entry point.',
            'Models/datasets are separate downloads; this command does not run GPU jobs.',
        ],
    }
    (out / 'workspace_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--artifacts', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--models-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--rebase-feature-paths', action='store_true', help='Trust and load archived feature .pth/.pt dictionaries on CPU to relocate their path strings alongside JSON manifests. Requires PyTorch; never use with an untrusted archive.')
    args = ap.parse_args()
    try:
        report = prepare_workspace(Path(__file__).resolve().parents[1], args.artifacts,
                                   args.data_root, args.models_root, args.output, args.rebase_feature_paths)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({'output': report['output'], 'relocated_text_files': len(report['changed_text_files'])}, indent=2))


if __name__ == '__main__':
    main()
