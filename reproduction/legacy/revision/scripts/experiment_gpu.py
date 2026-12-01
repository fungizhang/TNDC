"""Allow sharing ONLY with verified jobs launched by this revision task."""
import os,json,pwd,subprocess,time
from pathlib import Path
ROOT=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013')
PROJECT=Path('/home/zfj/NewEra/Projects/TNDC-main')
def claim(index,task,min_free_mib,memory_fraction):
 assert index in [1,2,3] and pwd.getpwuid(os.getuid()).pw_name=='zfj'
 g=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 selected=next([v.strip() for v in row.split(',')] for row in g.splitlines() if int(row.split(',')[0])==index)
 processes=[]
 for row in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
  if not row.strip():continue
  uuid,pid,mem=[v.strip() for v in row.split(',')];p=Path('/proc')/pid
  try:
   owner=pwd.getpwuid(p.stat().st_uid).pw_name
   cmd=(p/'cmdline').read_bytes().replace(b'\x00',b' ').decode() if owner=='zfj' else ''
  except FileNotFoundError:continue
  info=dict(uuid=uuid,pid=int(pid),owner=owner,memory=mem,cmd=cmd);processes.append(info)
  if uuid==selected[1]:
   if owner!='zfj' or str(ROOT/'scripts')+'/' not in cmd:
    raise RuntimeError('Selected GPU has a job outside this task; refusing shared launch')
 if int(selected[4])<min_free_mib:raise RuntimeError('Insufficient free memory for reserved experimental budget')
 record=dict(time=time.time(),task=task,gpu=selected,processes=processes,pid=os.getpid(),memory_fraction=memory_fraction)
 (ROOT/'logs'/f'{task}_gpu_check.json').write_text(json.dumps(record,indent=2))
 os.environ.update(CUDA_VISIBLE_DEVICES=selected[1],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='offline',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
 import torch
 torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(memory_fraction)
 return record
