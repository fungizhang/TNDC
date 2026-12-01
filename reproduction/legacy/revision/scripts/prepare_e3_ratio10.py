import os
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import sys,json,csv,hashlib,time
from pathlib import Path
from argparse import Namespace
import numpy as np
import torch
torch.set_num_threads(4)
from experiment_gpu import ROOT,PROJECT
sys.path.insert(0,str(PROJECT));import TNDC_mod_labels_mllm as core
B=Path('/home/zfj/NewEra/ExpResults/TNDC_R3')
S=B/'scalability_full_staged'
O=ROOT/'results/E3_ratio10_warm5';O.mkdir(exist_ok=False)
bundle_path=B/'scalability/clothing1m_noisy_full_dinov2.pth'
checkpoint=S/'checkpoints/clothing1m_full1m_seed42.pth'
b=torch.load(bundle_path,map_location='cpu',mmap=True,weights_only=False)
c=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert sorted(c['completed_labels'])==list(range(14))
args=Namespace(**json.loads((S/'stats_clothing1m_real_0.0_seed42_full1m_staged.json').read_text())['args'])
assert args.top_ratio==.9 and args.per_class_alpha=='none' and not args.no_confidence_correction
f=b['features'];n=torch.as_tensor(b['noisy_labels']);paths=b['image_paths']
assert len(n)==len(paths)==1000000
old=np.array(json.loads((S/'dino_mod_labels_clothing1m_real_0.0_seed42_full1m_staged.json').read_text()))
core.COUNT=core.Counters();core.set_seed(42)
_,replay,_=core.reassign_labels_by_centroid(f,n,None,c['rep_per_class'],args,torch.device('cpu'))
diff=int(np.count_nonzero(np.asarray(replay)!=old));print('BASELINE_MISMATCHES',diff,flush=True)
assert diff==0,'Full1M90% replay mismatch; abort without changing training labels'
args.top_ratio=.1
metrics,pred,reject=core.reassign_labels_by_centroid(f,n,None,c['rep_per_class'],args,torch.device('cpu'))
data=Path('/home/zfj/dataset/clothing1M')
source=ROOT/'results/E3/full1m_manifest.csv';target=O/'full1m_manifest.csv'
with source.open() as src,target.open('w',newline='') as dest:
 reader=csv.DictReader(src);w=csv.DictWriter(dest,fieldnames=reader.fieldnames);w.writeheader();count=0
 for i,r in enumerate(reader):
  assert int(r['index'])==i and int(r['original_label'])==int(n[i]) and int(r['tndc_label'])==int(old[i])
  assert str(Path(paths[i]).relative_to(data))==r['relative_path']
  r['tndc_label']=int(pred[i]);r['reject']=int(reject[i]);w.writerow(r);count+=1
assert count==1000000
audit=dict(status='complete',samples=count,changed=int(np.count_nonzero(pred!=n.numpy())),baseline90_exact_replay=True,top_ratio=.1,clean_labels_used=False,feature_bundle=str(bundle_path),arbitration_checkpoint=str(checkpoint),arbitration_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),baseline_manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),metrics=metrics,selection_note='10% requested after prior exploratory audits; hypothesis lower damage may improve training; full1m prototypes and arbitration are reused from the original full1m correction, not the natural-pair subset')
(O/'manifest_audit.json').write_text(json.dumps(audit,indent=2,default=lambda x:x.item()))
print('READY',json.dumps(audit,default=lambda x:x.item()),flush=True)
