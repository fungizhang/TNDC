"""Portable resource guard installed into a relocated TNDC workspace.

This module never starts a job, kills a process, or downloads a file by itself.
The historical claim signatures are retained; scientific training is unchanged.
"""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


def check_resources(gpus, processes, index, own_uid, min_free_mib, hour):
    """Pure policy check; memory units in the nvidia-smi rows are MiB."""
    selected = next((g for g in gpus if g['index'] == index), None)
    if selected is None:
        raise RuntimeError(f'Physical GPU {index} does not exist')
    if min_free_mib <= 0:
        raise ValueError('Expected peak memory must be positive')
    for process in processes:
        if process.get('uid') is None or process.get('used_mib') is None:
            raise RuntimeError('Cannot verify all GPU process owners and memory')
    if selected['free_mib'] < min_free_mib + 2048:
        raise RuntimeError('Insufficient free memory for expected peak plus 2 GiB reserve')
    own_mib = sum(p['used_mib'] for p in processes if p['uid'] == own_uid)
    if 8 <= hour < 22 and (own_mib + min_free_mib) * 1024 * 1024 > 48_000_000_000:
        raise RuntimeError('Daytime aggregate user memory budget of 48 GB would be exceeded')
    return {'selected': selected, 'processes': processes, 'own_usage_mib': own_mib,
            'expected_peak_mib': min_free_mib, 'reserve_mib': 2048, 'hour_asia_shanghai': hour}


def query_resources():
    import pwd  # Linux training host; tests use check_resources without /proc.
    raw = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    gpus = []
    for row in raw.splitlines():
        if not row.strip():
            continue
        index, uuid, total, used, free, util = [v.strip() for v in row.split(',')]
        gpus.append(dict(index=int(index), uuid=uuid, total_mib=int(total), used_mib=int(used), free_mib=int(free), utilization=int(util)))
    raw = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
        '--format=csv,noheader,nounits'], text=True)
    processes = []
    for row in raw.splitlines():
        if not row.strip():
            continue
        uuid, pid, memory = [v.strip() for v in row.split(',')]
        try:
            uid = Path('/proc', pid).stat().st_uid
            owner = pwd.getpwuid(uid).pw_name
        except FileNotFoundError:
            continue  # process exited between nvidia-smi and /proc lookup
        except (OSError, KeyError) as error:
            raise RuntimeError(f'Cannot verify owner of GPU process {pid}') from error
        try:
            memory = int(memory)
        except ValueError as error:
            raise RuntimeError(f'Cannot verify GPU memory of process {pid}') from error
        processes.append(dict(uuid=uuid, pid=int(pid), uid=uid, owner=owner, used_mib=memory))
    return gpus, processes


def claim(index, task, min_free_mib, memory_fraction):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    if not 0 < memory_fraction <= 1:
        raise ValueError('memory_fraction must be in (0, 1]')
    gpus, processes = query_resources()
    hour = datetime.now(ZoneInfo('Asia/Shanghai')).hour
    record = check_resources(gpus, processes, index, os.getuid(), min_free_mib, hour)
    record.update(task=task, time=time.time(), pid=os.getpid(), memory_fraction=memory_fraction,
                  all_gpu=gpus)
    (ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs' / f'{task}_gpu_check.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    print(json.dumps(record, indent=2), flush=True)
    # The physical UUID is unambiguous even if previous shell variables differ.
    os.environ.update(CUDA_VISIBLE_DEVICES=record['selected']['uuid'], HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='offline',
                      OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(memory_fraction, device=0)
    return record


def claim_gpu(index, task):
    # The older helper did not take an estimate. Preserve a conservative default;
    # callers can explicitly supply a validated peak for their GPU/model via env.
    expected = int(os.environ.get('TNDC_EXPECTED_GPU_MIB', '20000'))
    fraction = float(os.environ.get('TNDC_MEMORY_FRACTION', '0.9'))
    return claim(index, task, expected, fraction)
