"""Replace Qwen arbiter with existing local LLaVA-Med; fixed images and English question."""
from experiment_gpu import claim,ROOT,PROJECT
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
guard={'device':'cpu','threads':4}
import sys,json,csv,time,copy,contextlib,io
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
from PIL import Image
from argparse import Namespace
from correction_metrics import evaluate
sys.path.insert(0,str(PROJECT));import TNDC_mod_labels_mllm as core
B=Path('/home/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train')
O=ROOT/'results/clothing_oracle_arbiter_s42';O.mkdir(exist_ok=False)
def save(name,obj): (O/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item()))
args=Namespace(**json.loads((B/'tndc_results/stats_clothing1m_real_0.0_seed42_natural_pairs.json').read_text())['args'])
core.set_seed(42);core.COUNT=core.Counters()
b=torch.load(B/'clothing1m_natural_pairs_dinov2_protocol.pth',map_location='cpu',weights_only=False)
f=b['features'].cpu();y=b['clean_labels'].numpy();paths=b['image_paths']
n=np.array(json.loads((B/'clothing1m_natural_noisy_labels.json').read_text()))
names=b['class_names'];assert len(names)==14
records=list(csv.DictReader((ROOT/'results/E2/all_cluster_audit.csv').open()))
rng=np.random.default_rng(42);oldreps={};states={};members={}
for c in range(14):
 ix=np.flatnonzero(n==c);lab=np.load(ROOT/f'results/E2/cluster_labels_class_{c}.npy');q=[]
 for row in [r for r in records if int(r['observed_class'])==c]:
  key=(c,int(row['cluster_id']));g=ix[lab==key[1]];members[key]=g.tolist()
  drawn=rng.choice(g,size=min(5,len(g)),replace=False)
  assert drawn.tolist()==list(map(int,row['representatives'].split(';')))
  if row['accepted']=='True':q.extend(g.tolist())
 states[c]=copy.deepcopy(rng.bit_generator.state)
 if len(q)>1000:q=rng.choice(q,size=1000,replace=False).tolist()
 oldreps[c]=q if q else ix.tolist()
old=np.array(json.loads((ROOT/'results/E2/corrected_labels_replay.json').read_text()))
_,baseline,_=core.reassign_labels_by_centroid(f,torch.from_numpy(n).cpu(),torch.from_numpy(y).cpu(),oldreps,args,torch.device('cpu'))
assert np.array_equal(baseline,old)

assert args.top_ratio==0.9 and not args.no_confidence_correction
assert getattr(args,'per_class_alpha','none')=='none'

predictions={'Original':n};diagnostics={};cluster_audit=[]
for row in records:
 c=int(row['observed_class']);cid=int(row['cluster_id']);ids=list(map(int,row['representatives'].split(';')))
 g=np.array(members[c,cid]);truth=float(np.mean(y[g]==c));sample=float(np.mean(y[ids]==c))
 cluster_audit.append(dict(class_id=c,cluster_id=cid,size=len(g),target_fraction=truth,sample_truth_score=sample,mllm_score=float(row['credibility']),mllm_accept=row['accepted']=='True',sample_oracle_accept=sample>=args.threshold,full_oracle_accept=truth>=args.threshold))
save('cluster_audit.json',cluster_audit)
for method in ['MLLM','Oracle_same5','Oracle_fullcluster']:
 if method=='MLLM': reps=oldreps
 else:
  accepted={c:[] for c in range(14)}
  field='sample_oracle_accept' if method=='Oracle_same5' else 'full_oracle_accept'
  for row in cluster_audit:
   if row[field]:accepted[row['class_id']].extend(members[row['class_id'],row['cluster_id']])
  reps={}
  for c,q in accepted.items():
   rr=np.random.default_rng();rr.bit_generator.state=states[c]
   if len(q)>1000:q=rr.choice(q,size=1000,replace=False).tolist()
   reps[c]=q if q else np.flatnonzero(n==c).tolist()
 diagnostics[method]=[dict(class_id=c,name=names[c],support=len(q),purity=float(np.mean(y[q]==c)),truth_counts=np.bincount(y[q],minlength=14).tolist()) for c,q in reps.items()]
 save(method+'_prototype_support.json',reps)
 for ratio in [.5,.9]:
  args.top_ratio=ratio
  _,pred,_=core.reassign_labels_by_centroid(f,torch.from_numpy(n),torch.from_numpy(y),reps,args,torch.device('cpu'))
  pred=np.asarray(pred);key=method+'_'+str(int(100*ratio));predictions[key]=pred
  if method=='MLLM':
   expected=old if ratio==.9 else np.array(json.loads((ROOT/'results/clothing_ratio50_qwen25_s42/labels.json').read_text()))
   assert np.array_equal(pred,expected)
  save('labels_'+key+'.json',pred.tolist())
save('prototype_diagnostics.json',diagnostics)
s=evaluate(O,y,n,predictions,names)
save('protocol.json',dict(seed=42,threshold=args.threshold,ratios=[.5,.9],representatives='Exact495 fixed E2 images in99 clusters',change='Replace per-image MLLM binary judgment by clean_label==observed_class for the same5 representatives; fullcluster oracle replaces estimated proportion by actual full-cluster proportion',fixed='Features, clustering, threshold0.4, maximum1000 support, single prototype, per-class RNG states, ranking and fallback unchanged',baseline90_and50_exact=True,limitation='Ground-truth oracle diagnosis on the same data, not deployable or human reannotation; fullcluster is additional sampling diagnostic, not guaranteed upper bound; accepted mixed clusters remain mixed'))
save('result.json',dict(status='complete',groups=s['groups']))
print('RESULT',json.dumps(s['groups']),flush=True)
