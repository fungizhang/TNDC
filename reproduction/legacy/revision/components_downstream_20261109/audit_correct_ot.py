"""Frozen DINOv2 OT-Filter* component. No labels from ground truth used for correction."""
import os,sys,time,json,random,hashlib,importlib.util
from pathlib import Path
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,torch
from scipy.spatial.distance import cdist
from common import HERE,ROOT,save,sha
torch.set_num_threads(2)
source=ROOT.parent/'6_OT-Filter/opt.py';spec=importlib.util.spec_from_file_location('official_ot',source);otmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(otmod)

import warnings
original_sinkhorn=otmod.ot.sinkhorn
audit=[]
def checked_sinkhorn(a,b,c,reg,*args,**kwargs):
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always')
  base=original_sinkhorn(a,b,c,reg,*args,**kwargs)
 if not any('converge' in str(w.message) for w in caught):return base
 opts=dict(kwargs);opts['numItermax']=10000
 with warnings.catch_warnings(record=True) as repeat:
  warnings.simplefilter('always');stable=original_sinkhorn(a,b,c,reg,*args,**opts)
 x=base[0] if isinstance(base,tuple) else base
 y=stable[0] if isinstance(stable,tuple) else stable
 audit.append(dict(shape=list(x.shape),base_row_l1=float(np.abs(x.sum(1)-a).sum()),stable_row_l1=float(np.abs(y.sum(1)-a).sum()),base_col_l1=float(np.abs(x.sum(0)-b).sum()),stable_col_l1=float(np.abs(y.sum(0)-b).sum()),argmax_changed=int((x.argmax(0)!=y.argmax(0)).sum()),still_warns=[str(w.message) for w in repeat]))
 return stable
otmod.ot.sinkhorn=checked_sinkhorn

sys.path.insert(0,str(ROOT/'scripts'));from correction_metrics import evaluate
for dataset in ['OxfordPets','Food101','UCF101']:
 ck=torch.load(ROOT/'results/E6'/f'{dataset}_features.pth',map_location='cpu',weights_only=False)
 features=ck['features'].numpy();assert np.isfinite(features).all()
 for rate in [.2,.4,.6,.8]:
  tag=f'E6_{dataset}_{rate:.1f}';src=ROOT/'results/E6'/tag;out=HERE/'audit_corrections'/tag;out.mkdir(parents=True,exist_ok=True)
  if (out/'result.json').exists():continue
  m=json.loads((src/'manifest.json').read_text());assert m['image_paths']==ck['image_paths'];noisy=np.array(json.loads((src/'noisy_labels.json').read_text()));k=len(m['class_names']);n=len(noisy);assert n==len(features)
  random.seed(42);np.random.seed(42);start=time.time()
  def centers(labels,keep):
   cs=[];ids=[]
   for c in range(k):
    f=features[(labels==c)&keep]
    if len(f):cs.append(otmod.k_barycenter(f.T,1,10.).T[0]);ids.append(c)
   return np.array(cs),ids
  def propagate(cs,ids):
   assert len(ids)>0
   cost=cdist(cs,features,metric='euclidean');plan=otmod.label_reg(np.ones(len(ids))/len(ids),np.ones(n)/n,cost,ids,k,10.)
   assert np.isfinite(plan).all() and plan.sum()>0
   _,labels=otmod.label_propagation_analysis(plan,ids,k);return labels
  cs,ids=centers(noisy,np.ones(n,dtype=bool));first=propagate(cs,ids);cs,ids=centers(noisy,first==noisy);pred=propagate(cs,ids)
  save(out/'OT_Filter_star_labels.json',pred.tolist())
  protocol=dict(dataset=dataset,rate=rate,seed=42,n=n,feature_sha256=sha(ROOT/'results/E6'/f'{dataset}_features.pth'),manifest_sha256=sha(src/'manifest.json'),noise_sha256=sha(src/'noisy_labels.json'),source=str(source),source_sha256=sha(source),lambd=10.,barycenters_per_class=1,passes=2,refined_classes=ids,feature_policy='same saved frozen DINOv2 features, unchanged scale; no trained OT backbone or warmup',scope='OT-Filter* extracted correction component; not complete OT-Filter',clean_labels_used_for='evaluation only after correction',no_samples_filtered=True)
  save(out/'protocol.json',protocol)
  summary=evaluate(out,np.array(m['clean_labels']),noisy,{'Original':noisy,'OT_Filter_star':pred,'TNDC':np.array(json.loads((src/'TNDC_labels.json').read_text()))},m['class_names'])
  save(out/'result.json',dict(status='complete',seconds=time.time()-start,groups=summary['groups']));print(json.dumps(dict(dataset=dataset,rate=rate,seconds=time.time()-start)),flush=True)
save(HERE/'audit_correction_complete.json',dict(status='complete',settings=12))

comparisons=[]
for f in (HERE/'audit_corrections').glob('*/OT_Filter_star_labels.json'):
 old=json.loads((HERE/'corrections'/f.parent.name/f.name).read_text());new=json.loads(f.read_text())
 comparisons.append(dict(setting=f.parent.name,n=len(old),changed=sum(a!=b for a,b in zip(old,new))))
save(HERE/'ot_numerical_audit.json',dict(solver_checks=audit,label_checks=comparisons))
