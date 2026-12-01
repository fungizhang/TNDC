"""Read-only audit of R3 inputs; writes only this R4 run's results."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import csv,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
ROOT=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013')
R3=Path('/home/zfj/NewEra/ExpResults/TNDC_R3')
OUT=ROOT/'results/E1';OUT.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def savecsv(name,rows):
 with open(OUT/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
p=R3/'natural_ndc_clean_train'
bundle_path=p/'clothing1m_natural_pairs_dinov2_protocol.pth'
noise_path=p/'clothing1m_natural_noisy_labels.json'
pred_path=p/'tndc_results/dino_mod_labels_clothing1m_real_0.0_seed42_natural_pairs.json'
mask_path=p/'tndc_results/open_set_mask_clothing1m_real_0.0_seed42_natural_pairs.json'
b=torch.load(bundle_path,map_location='cpu',weights_only=False)
y=b['clean_labels'].numpy();n=np.array(json.loads(noise_path.read_text()));pred=np.array(json.loads(pred_path.read_text()));reject=np.array(json.loads(mask_path.read_text()),dtype=bool)
paths=b['image_paths'];names=b['class_names']
assert len(y)==len(n)==len(pred)==len(reject)==len(paths)==24637
assert len(set(paths))==len(paths)
official=Path('/home/zfj/dataset/clothing1M')
def label_map(name):
 return {line.split()[0].removeprefix('images/'):int(line.split()[1]) for line in (official/name).read_text().splitlines()}
clean_map=label_map('clean_label_kv.txt');noisy_map=label_map('noisy_label_kv.txt')
for i,path in enumerate(paths):
 rel=str(Path(path).relative_to(official))
 assert clean_map[rel]==y[i] and noisy_map[rel]==n[i],(i,path)
ndc=[]
for c in range(14):
 counts=np.bincount(y[n==c],minlength=14)
 if counts[c]<max(np.delete(counts,c)):ndc.append(c)
assert ndc==[2,4]
bc=n==y;ac=pred==y;changed=pred!=n
def ratio(a,b):return float(a/b) if b else None
def row(group,sel):
 count=int(sel.sum());cw=int((sel&bc&~ac).sum());wc=int((sel&~bc&ac).sum());ww=int((sel&~bc&~ac&changed).sum());ch=int((sel&changed).sum());wrong=int((sel&~bc).sum())
 before=int((sel&bc).sum());after=int((sel&ac).sum())
 assert after-before==wc-cw and ch==cw+wc+ww
 return dict(group=group,samples=count,before_correct=before,after_correct=after,before_accuracy_pct=100*before/count,after_accuracy_pct=100*after/count,gain_pp=100*(after-before)/count,correct_to_wrong=cw,wrong_to_correct=wc,wrong_to_other_wrong=ww,correct_unchanged=int((sel&bc&ac).sum()),wrong_unchanged=int((sel&~bc&~ac&~changed).sum()),changed=ch,correction_precision=ratio(wc,ch),correction_recall=ratio(wc,wrong),clean_damage_rate=ratio(cw,before),rejected=int((sel&reject).sum()),retained_accuracy=ratio(int((sel&~reject&ac).sum()),int((sel&~reject).sum())))
classes=[row(f'{c}:{names[c]}',n==c) for c in range(14)]
isndc=np.isin(n,ndc)
groups=[row('all',np.ones(len(y),dtype=bool)),row('NDC',isndc),row('non_NDC',~isndc)]
assert abs(groups[0]['before_accuracy_pct']-61.73641271258676)<1e-8
assert abs(groups[0]['after_accuracy_pct']-59.43093720826399)<1e-8
savecsv('per_class.csv',classes);savecsv('groups.csv',groups)
savecsv('sample_transitions.csv',[dict(index=i,path=path,observed=int(n[i]),clean=int(y[i]),corrected=int(pred[i]),rejected=bool(reject[i]),ndc=bool(isndc[i]),transition=('correct_unchanged' if bc[i] and ac[i] else 'correct_to_wrong' if bc[i] else 'wrong_to_correct' if ac[i] else 'wrong_to_other_wrong' if changed[i] else 'wrong_unchanged')) for i,path in enumerate(paths)])
summary=dict(status='complete',source_hashes={str(f):sha(f) for f in [bundle_path,noise_path,pred_path,mask_path]},ndc_ids=ndc,groups=groups,negative_classes_sorted=sorted(classes,key=lambda x:x['gain_pp']),evaluation='All paired images; rejected labels retained as stored; subsets fixed by original observed labels; official path alignment verified.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({'E1':groups},indent=2),flush=True)
# Full data labels must align to the saved feature order, never assume list order.
full_path=R3/'scalability/clothing1m_noisy_full_dinov2.pth'
if full_path.exists():
 full=torch.load(full_path,map_location='cpu',weights_only=False,mmap=True)
 print('FULL_BUNDLE_KEYS',list(full),flush=True)
 for k,v in full.items():
  if k!='features':print('FULL_FIELD',k,str(v)[:500],flush=True)
 fp=full.get('image_paths');fn=full.get('noisy_labels')
 if fp is not None and fn is not None:
  f=np.asarray(json.loads((R3/'scalability_full_staged/dino_mod_labels_clothing1m_real_0.0_seed42_full1m_staged.json').read_text()))
  fm=np.asarray(json.loads((R3/'scalability_full_staged/open_set_mask_clothing1m_real_0.0_seed42_full1m_staged.json').read_text()))
  fn=np.asarray(fn)
  assert len(fp)==len(fn)==len(f)==len(fm)==1000000
  assert len(set(fp))==1000000
  for i,path in enumerate(fp):assert noisy_map[str(Path(path).relative_to(official))]==int(fn[i])
  d=ROOT/'results/E3';d.mkdir(parents=True,exist_ok=True)
  with open(d/'full1m_manifest.csv','w',newline='') as handle:
   w=csv.writer(handle);w.writerow(['index','relative_path','original_label','tndc_label','reject'])
   for i,path in enumerate(fp):w.writerow([i,str(Path(path).relative_to(official)),int(fn[i]),int(f[i]),int(fm[i])])
  info=dict(samples=len(f),changed=int((f!=fn).sum()),rejected=int(fm.sum()),feature_bundle=str(full_path),manifest_sha256=sha(d/'full1m_manifest.csv'))
  (d/'manifest_audit.json').write_text(json.dumps(info,indent=2));print('E3_MANIFEST',json.dumps(info),flush=True)
