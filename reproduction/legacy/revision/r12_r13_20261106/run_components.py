"""Same frozen-feature components as E5, paired to each exact E6 input."""
import os,sys,json,hashlib,importlib.util,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'scripts'))
import torch,numpy as np
from correction_metrics import evaluate
dataset,rate=sys.argv[1:3]
tag=f'E6_{dataset}_{float(rate):.1f}'
src=ROOT/'results/E6'/tag
out=HERE/'results'/tag;out.mkdir(parents=True,exist_ok=True)
if (out/'result.json').exists():raise SystemExit(0)
m=json.loads((src/'manifest.json').read_text())
ck=torch.load(ROOT/'results/E6'/f'{dataset}_features.pth',map_location='cpu',weights_only=False)
assert ck['image_paths']==m['image_paths']
clean=np.asarray(m['clean_labels']);assert np.array_equal(ck['clean_labels'].numpy(),clean)
noisy=np.array(json.loads((src/'noisy_labels.json').read_text()))
tndc=np.array(json.loads((src/'TNDC_labels.json').read_text()))
assert json.loads((src/'result.json').read_text())['status']=='complete'
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(int(os.environ['JOB_MEMORY_MIB'])/torch.cuda.get_device_properties(0).total_memory*1048576)
feats=ck['features'].cuda();ys=torch.from_numpy(noisy).cuda();n=len(clean);k=len(m['class_names'])
project=Path('/home/zfj/NewEra/Projects/TNDC-main')
preds={'Original':noisy,'TNDC':tndc};hashes={}
for method,rel,fn,kwargs in [('LRA_star','4_LRA/utils/knn_utils.py','sample_knn_labels',dict(k=10,weighted=True)),('DLD_star','5_DLD/utils/pre_correction.py','label_distribution',dict(k=50,weighted=True,use_cosine_similarity=True))]:
 path=project/rel;hashes[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
 spec=importlib.util.spec_from_file_location(method,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 torch.manual_seed(42);np.random.seed(42);p=[]
 with torch.no_grad():
  for s in range(0,n,256):
   y,_=getattr(mod,fn)(feats[s:s+256],ys[s:s+256],feats,ys,n_class=k,**kwargs)
   p.extend(y.cpu().tolist())
 preds[method]=np.array(p);(out/(method+'_labels.json')).write_text(json.dumps(p))
 print('FINISHED',dataset,rate,method,flush=True)
summary=evaluate(out,clean,noisy,preds,m['class_names'])
(out/'protocol.json').write_text(json.dumps(dict(seed=42,input=str(src),noise_sha256=hashlib.sha256((src/'noisy_labels.json').read_bytes()).hexdigest(),source_hashes=hashes,scope='E5 fixed-feature LRA* and DLD* components, not full training; all images evaluated before open-set filtering; same feature, image order and noise as TNDC',batch_size=256),indent=2))
(out/'result.json').write_text(json.dumps(dict(status='complete',groups=summary['groups']),indent=2))
