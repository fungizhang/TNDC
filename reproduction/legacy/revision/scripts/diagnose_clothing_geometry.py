import os
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import json,time
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix
torch.set_num_threads(4)
R=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013')
B=Path('/home/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train')
O=R/'results/clothing_geometry_s42';O.mkdir(exist_ok=False)
def save(name,obj):
 (O/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
b=torch.load(B/'clothing1m_natural_pairs_dinov2_protocol.pth',map_location='cpu',weights_only=False)
f=b['features'].float();y=np.asarray(b['clean_labels']);names=b['class_names'];C=len(names);N=len(y)
n=np.asarray(json.loads((B/'clothing1m_natural_noisy_labels.json').read_text()))
def norm(x):return torch.nn.functional.normalize(x-x.mean(1,keepdim=True),dim=1)
z=norm(f)
def metrics(pred):
 cm=confusion_matrix(y,pred,labels=np.arange(C));acc=cm.diagonal()/cm.sum(1)
 return dict(accuracy=float(np.mean(pred==y)),macro_accuracy=float(acc.mean()),per_class=acc,confusion=cm)
def margin_summary(m):
 return dict(positive_fraction=float(np.mean(m>0)),median=float(np.median(m)),quantiles=np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
support={int(c):v for c,v in json.loads((R/'results/clothing_oracle_arbiter_s42/MLLM_prototype_support.json').read_text()).items()}
cent=norm(torch.stack([f[support[c]].mean(0) for c in range(C)]))
sim=(z@cent.T).numpy();true_sim=sim[np.arange(N),y];wrong=sim.copy();wrong[np.arange(N),y]=-np.inf
margin=true_sim-wrong.max(1);pred=sim.argmax(1)
geometry=dict(nearest_original_prototype=metrics(pred),true_vs_wrong_margin=margin_summary(margin))
for ratio,folder,file in [(50,'clothing_ratio50_qwen25_s42','labels.json'),(90,'E2','corrected_labels_replay.json')]:
 corrected=np.asarray(json.loads((R/'results'/folder/file).read_text()))
 masks={'correct_to_wrong':(n==y)&(corrected!=y),'wrong_to_correct':(n!=y)&(corrected==y),'original_correct_unchanged':(n==y)&(corrected==n)}
 geometry[str(ratio)]={key:dict(n=int(mask.sum()),**margin_summary(margin[mask])) for key,mask in masks.items()}
cp=(1-cent@cent.T).numpy();pairs=sorted([(float(cp[i,j]),names[i],names[j]) for i in range(C) for j in range(i+1,C)])
geometry['prototype_distance_matrix']=cp;geometry['closest_pairs']=pairs[:15]
save('original_geometry.json',geometry)
pure={c:np.asarray([i for i in ids if y[i]==c]) for c,ids in support.items()}
methods=['restricted_pure_centroid','full_pure_centroid','knn1','knn5','knn15']
preds={m:np.full(N,-1,dtype=int) for m in methods};folds=[];foldid=np.full(N,-1);cv_margin=np.zeros(N)
start=time.time()
for fold,(train,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(N),y)):
 foldid[test]=fold;trainmask=np.zeros(N,dtype=bool);trainmask[train]=True
 rows=[];restricted=[];full=[]
 for c in range(C):
  a=pure[c][trainmask[pure[c]]];q=train[y[train]==c];assert len(a)>0
  restricted.append(f[a].mean(0));full.append(f[q].mean(0));rows.append(dict(class_id=c,restricted=len(a),full=len(q)))
 for method,centers in [('restricted_pure_centroid',restricted),('full_pure_centroid',full)]:
  sims=(z[test]@norm(torch.stack(centers)).T).numpy();preds[method][test]=sims.argmax(1)
  if method=='full_pure_centroid':
   t=sims[np.arange(len(test)),y[test]].copy();sims[np.arange(len(test)),y[test]]=-np.inf;cv_margin[test]=t-sims.max(1)
 reference=z[train].T.contiguous()
 for startidx in range(0,len(test),128):
  ix=test[startidx:startidx+128];sims=z[ix]@reference
  neighbors=sims.topk(15,dim=1,largest=True,sorted=True).indices.numpy();labs=y[train[neighbors]]
  for k in [1,5,15]:
   # Uniform majority; ties resolved by nearest neighbor belonging to a tied class.
   votes=(labs[:,:k,None]==np.arange(C)).sum(1);tied=votes==votes.max(1,keepdims=True)
   out=[]
   for j in range(len(ix)):out.append(next(int(c) for c in labs[j,:k] if tied[j,c]))
   preds['knn'+str(k)][ix]=out
 folds.append(dict(fold=fold,train=len(train),test=len(test),supports=rows));print('FOLD_COMPLETE',fold,'seconds',time.time()-start,flush=True)
assert all(np.all(v>=0) for v in preds.values())
results={m:metrics(p) for m,p in preds.items()}
paired={}
base=preds['full_pure_centroid']==y
for m in methods:
 good=preds[m]==y;paired[m]=dict(centroid_wrong_method_correct=int((~base&good).sum()),centroid_correct_method_wrong=int((base&~good).sum()))
save('result.json',dict(status='complete',n=N,original_label_accuracy=float(np.mean(n==y)),cv_results=results,paired_vs_full_centroid=paired,full_centroid_margin=margin_summary(cv_margin),elapsed_seconds=time.time()-start))
save('protocol.json',dict(seed=42,folds=folds,metric='Correlation distance on identical frozen DINO features; class centroid is mean of raw features then row-centered and normalized',evaluation='Stratified5-fold out-of-fold prediction; each query excluded from all references and centroid construction',reference_labels='Dataset clean labels used for oracle diagnosis, not practical noisy-label training',restricted_reference='Previously selected MLLM support, filtered to correct classes and intersected with each training fold; original fallback pool retained for windbreaker',knn=[1,5,15],knn_weighting='uniform, tie broken by nearest neighbor in tied classes',limit='Single fixed partition; no test tuning of k. Existing cluster selection used all feature vectors before CV; restricted-reference comparison is diagnostic, not strict inductive deployment. Possible distinct near-duplicate images not deduplicated. No claim of universal feature separability or practical TNDC accuracy.'))
np.savez_compressed(O/'predictions.npz',truth=y,observed=n,fold=foldid,original_margin=margin,full_cv_margin=cv_margin,**preds)
print('FINAL',json.dumps({m:dict(accuracy=v['accuracy'],macro_accuracy=v['macro_accuracy']) for m,v in results.items()}),flush=True)
