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
O=ROOT/'results/clothing_pure_prototype_s42';O.mkdir(exist_ok=False)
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


previous=ROOT/'results/clothing_oracle_arbiter_s42'
predictions={'Original':n};diagnostics={}
for method in ['MLLM','Oracle_same5','Oracle_fullcluster']:
 reps={int(c):q for c,q in json.loads((previous/(method+'_prototype_support.json')).read_text()).items()}
 pure={c:[i for i in q if y[i]==c] for c,q in reps.items()}
 assert all(len(q)>0 for q in pure.values()),'Empty pure support requires explicit handling, no silent fallback'
 assert all(all(y[i]==c for i in q) for c,q in pure.items())
 diagnostics[method]=[dict(class_id=c,name=names[c],original_support=len(reps[c]),pure_support=len(q),removed=len(reps[c])-len(q),purity=1.0,original_pool_is_fallback=(method=='MLLM' and not any(r['accepted']=='True' for r in records if int(r['observed_class'])==c))) for c,q in pure.items()]
 save(method+'_pure_support.json',pure)
 for ratio in [.5,.9]:
  args.top_ratio=ratio;key=method+'_'+str(int(100*ratio))
  _,replay,_=core.reassign_labels_by_centroid(f,torch.from_numpy(n),torch.from_numpy(y),reps,args,torch.device('cpu'))
  expected=np.array(json.loads((previous/('labels_'+key+'.json')).read_text()))
  assert np.array_equal(replay,expected)
  predictions[key]=expected
  _,pred,_=core.reassign_labels_by_centroid(f,torch.from_numpy(n),torch.from_numpy(y),pure,args,torch.device('cpu'))
  predictions[key+'_pure']=np.asarray(pred)
  save('labels_'+key+'_pure.json',np.asarray(pred).tolist())
save('prototype_diagnostics.json',diagnostics)
s=evaluate(O,y,n,predictions,names)
save('protocol.json',dict(seed=42,ratios=[.5,.9],baseline_all6_exact_replay=True,change='Filter each previously saved prototype support set by clean_label==target_class; no resampling or refill',fixed='Features, cluster assignments, accepted clusters, support candidate identities, single mean prototype and correction rule unchanged',fallback='For classes with no MLLM-accepted cluster, filter the SAME original fallback pool by truth; explicitly flagged in diagnostics. No external samples added. Oracle acceptance arms do not use this fallback if all classes have accepted support.',limitation='Ground truth used to construct prototypes on the evaluated subset; diagnostic only, not independent test or deployable method. Support count decreases, so purity and support size effects cannot be separated.'))
save('result.json',dict(status='complete',groups=s['groups']))
print('RESULT',json.dumps(s['groups']),flush=True)
