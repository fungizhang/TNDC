"""Frozen DINOv2 OT-Filter* component. No labels from ground truth used for correction."""
import os,sys,time,json,random,hashlib,importlib.util
from pathlib import Path
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,torch
from scipy.spatial.distance import cdist
from common import HERE,ROOT,save,sha
torch.set_num_threads(2)
source=ROOT.parent/'6_OT-Filter/opt.py';spec=importlib.util.spec_from_file_location('official_ot',source);otmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(otmod)
sys.path.insert(0,str(ROOT/'scripts'));from correction_metrics import evaluate
for dataset in ['OxfordPets','Food101','UCF101']:
 ck=torch.load(ROOT/'results/E6'/f'{dataset}_features.pth',map_location='cpu',weights_only=False)
 features=ck['features'].numpy();assert np.isfinite(features).all()
 for rate in [.2,.4,.6,.8]:
  tag=f'E6_{dataset}_{rate:.1f}';src=ROOT/'results/E6'/tag;out=HERE/'corrections'/tag;out.mkdir(parents=True,exist_ok=True)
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
save(HERE/'correction_complete.json',dict(status='complete',settings=12))
