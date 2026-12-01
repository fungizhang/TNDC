"""Replay R3 natural pairs with recorded judgments, never invent old logs."""
from gpu_guard import claim_gpu,ROOT
guard=claim_gpu(1,'E2_replay')
import sys,json,time,csv,hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
torch.set_num_threads(4)
SOURCE=Path('/home/zfj/NewEra/Projects/TNDC-main')
sys.path.insert(0,str(SOURCE))
import TNDC_mod_labels_mllm as core
R3=Path('/home/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train')
out=ROOT/'results/E2';out.mkdir(parents=True,exist_ok=True)
old=json.loads((R3/'tndc_results/stats_clothing1m_real_0.0_seed42_natural_pairs.json').read_text())
from argparse import Namespace
args=Namespace(**old['args'])
core.set_seed(args.seed);core.COUNT=core.Counters();rng=np.random.default_rng(args.seed)
bundle=torch.load(R3/'clothing1m_natural_pairs_dinov2_protocol.pth',map_location='cpu',weights_only=False)
features=bundle['features'].cuda();clean=bundle['clean_labels'].cuda();paths=bundle['image_paths'];names=bundle['class_names']
noisy=torch.tensor(json.loads((R3/'clothing1m_natural_noisy_labels.json').read_text()),device='cuda')
args.save_dir=str(out);args.tag='natural_pairs_replay'
cluster_map={};records=[];calls=[]
original_cluster=core._cluster_one_class
class_order=iter(sorted(noisy.unique().tolist()))
def capture_clusters(feats,args):
 c=next(class_order);labels=original_cluster(feats,args)
 indices=np.flatnonzero(noisy.cpu().numpy()==c)
 for cid in np.unique(labels):
  members=indices[labels==cid];cluster_map[tuple(members.tolist())]=(c,int(cid))
 np.save(out/f'cluster_labels_class_{c}.npy',labels)
 return labels
core._cluster_one_class=capture_clusters
arbiter=core.MLLMArbiter(args.mllm_path,max_new_tokens=args.mllm_max_new_tokens,prompt_template=args.prompt_template)
def record_judgment(arbiter,sample_indices,noisy_label_idx,clean_labels_np,image_paths,class_names,n_sample=3,threshold=.6,rng=None,verbose=False):
 sampled=rng.choice(sample_indices,size=min(n_sample,len(sample_indices)),replace=False)
 jud=[]
 for i in sampled:
  image=Image.open(image_paths[i]).convert('RGB')
  # Reproduce the original bool judgment. Exceptions logged by core count as false.
  answer=bool(arbiter.judge(image,class_names[noisy_label_idx]));jud.append(answer)
  calls.append(dict(index=int(i),path=image_paths[i],target=int(noisy_label_idx),answer=answer))
 c,cid=cluster_map[tuple(sample_indices)]
 truths=clean_labels_np[sample_indices];counts=np.bincount(truths,minlength=len(names));mx=counts.max();dom=np.flatnonzero(counts==mx)
 score=float(np.mean(jud));accept=score>=threshold
 records.append(dict(observed_class=c,class_name=names[c],cluster_id=cid,size=len(sample_indices),dominant_ids=';'.join(map(str,dom.tolist())),dominant_names=';'.join(names[d] for d in dom),purity=float(mx/len(truths)),target_fraction=float(np.mean(truths==c)),credibility=score,accepted=accept,agreement_with_dominant=bool(accept==(dom[0]==c)) if len(dom)==1 else None,representatives=';'.join(map(str,sampled.tolist())),judgments=';'.join(map(str,jud))))
 (out/'cluster_audit_partial.json').write_text(json.dumps(records,indent=2))
 return score
core.is_representative_by_mllm=record_judgment
start=time.time()
cluster_stats,_,reps=core.hdbscan_cluster_analysis(features,noisy,clean,names,paths,arbiter,args,rng)
result,pred,mask=core.reassign_labels_by_centroid(features,noisy,clean,reps,args,torch.device('cuda:0'))
oldpred=np.array(json.loads((R3/'tndc_results/dino_mod_labels_clothing1m_real_0.0_seed42_natural_pairs.json').read_text()))
pred=np.asarray(pred)
info=dict(status='complete',evidence_type='new replay with original configuration; not a recovered historical judgment log',prediction_mismatches=int((pred!=oldpred).sum()),total=len(pred),elapsed_seconds=time.time()-start,results=result,source=str(SOURCE),core_sha256=hashlib.sha256((SOURCE/'TNDC_mod_labels_mllm.py').read_bytes()).hexdigest(),gpu=guard,cluster_stats=cluster_stats)
for filename,rows in [('all_cluster_audit.csv',records),('ndc_cluster_audit.csv',[r for r in records if r['observed_class'] in [2,4]])]:
 with open(out/filename,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'judgments.json').write_text(json.dumps(calls,indent=2))
(out/'summary.json').write_text(json.dumps(info,indent=2))
(out/'corrected_labels_replay.json').write_text(json.dumps(pred.tolist()))
print('REPLAY_SUMMARY',json.dumps({k:info[k] for k in ['status','prediction_mismatches','total','elapsed_seconds']}),flush=True)
