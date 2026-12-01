"""Run one restored paper experiment through the portable GPU resource guard.

Example: python tools/run_experiment.py --runtime ./runtime --gpu 0
  --memory-mib 5000 --script downstream_20261108/train.py --
  --method DSS --dataset OxfordPets --rate 0.4 --condition tndc
"""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True, help='Physical GPU index')
    p.add_argument('--memory-mib', type=int, required=True, help='Conservative peak estimate, excluding the additional 2 GiB reserve')
    p.add_argument('--memory-fraction', type=float, default=0.9)
    p.add_argument('--script', required=True, help='Script path relative to the canonical revision directory')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = p.parse_args()
    revision = args.runtime.resolve() / 'project' / 'revision4_20261013'
    script = (revision / args.script).resolve()
    if not script.is_relative_to(revision.resolve()) or not script.is_file():
        p.error('Script must exist inside the restored revision directory')
    # Do not initialize CUDA in the wrapper: set the same visible physical card
    # and let the selected historical script initialize it after these checks.
    from runtime_gpu_guard import query_resources, check_resources
    from datetime import datetime
    from zoneinfo import ZoneInfo
    gpus, processes = query_resources()
    record = check_resources(gpus, processes, args.gpu, os.getuid(), args.memory_mib,
                             datetime.now(ZoneInfo('Asia/Shanghai')).hour)
    import json
    print(json.dumps(record, indent=2), flush=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=record['selected']['uuid'],
                      TNDC_DOWNSTREAM_MANAGED='1', R12_R13_MANAGED='1', JOB_MEMORY_MIB=str(args.memory_mib),
                      TNDC_COMPONENTS_MANAGED='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      WANDB_MODE='offline', TNDC_EXPECTED_GPU_MIB=str(args.memory_mib),
                      TNDC_MEMORY_FRACTION=str(args.memory_fraction))
    rest = args.arguments
    if rest[:1] == ['--']:
        rest = rest[1:]
    # Historical scripts with their own --gpu must agree with the guarded card.
    import ast
    tree = ast.parse(script.read_text(encoding='utf8'))
    has_gpu = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument' and any(isinstance(v, ast.Constant) and v.value == '--gpu' for v in n.args) for n in ast.walk(tree))
    if has_gpu:
        if '--gpu' in rest:
            i = rest.index('--gpu')
            if i + 1 >= len(rest) or int(rest[i + 1]) != args.gpu:
                p.error('Historical --gpu must match the guarded physical GPU')
        elif any(v.startswith('--gpu=') for v in rest):
            if any(int(v.split('=',1)[1]) != args.gpu for v in rest if v.startswith('--gpu=')):
                p.error('Historical --gpu must match the guarded physical GPU')
        else:
            rest += ['--gpu', str(args.gpu)]
    sys.argv = [str(script)] + rest
    sys.path.insert(0, str(script.parent))
    sys.path.insert(1, str(revision / 'scripts'))
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
