import os,json,subprocess,time,pwd
from pathlib import Path
ROOT=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013')
def claim_gpu(index,task):
 assert pwd.getpwuid(os.getuid()).pw_name=='zfj'
 g=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 a=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
 gpu=[x.strip() for x in next(s for s in g.splitlines() if s.split(',')[0].strip()==str(index)).split(',')]
 processes=[]
 for line in a.splitlines():
  if not line.strip():continue
  fields=[x.strip() for x in line.split(',')];pid=int(fields[1])
  try:owner=pwd.getpwuid(Path(f'/proc/{pid}').stat().st_uid).pw_name
  except FileNotFoundError:owner='exited'
  processes.append(dict(uuid=fields[0],pid=pid,owner=owner,memory=fields[-1]))
 record=dict(time=time.time(),task=task,selected=gpu,processes=processes,own_pid=os.getpid(),own_uid=os.getuid(),all_gpu=g)
 (ROOT/'logs').mkdir(parents=True,exist_ok=True)
 (ROOT/'logs'/f'{task}_gpu_check.json').write_text(json.dumps(record,indent=2))
 selected=[p for p in processes if p['uuid']==gpu[1] and p['owner']!='exited']
 if selected:raise RuntimeError(f'Selected GPU has existing work; no launch: {selected}')
 if int(gpu[4])>256 or int(gpu[5])>10:raise RuntimeError('Selected GPU is active or memory is not clear; no launch')
 os.environ['CUDA_VISIBLE_DEVICES']=gpu[1]
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
 os.environ['HF_DATASETS_OFFLINE']='1';os.environ['WANDB_MODE']='offline'
 os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
 return record
