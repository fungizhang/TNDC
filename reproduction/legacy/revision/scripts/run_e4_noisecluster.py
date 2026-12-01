"""Full NoiseCluster correction stage with trained and fixed feature versions.
No downstream retraining is claimed. Official CIFAR20 method is adapted to
the existing 100-class IDN labels and full 50k training pool, not retuned.
"""
import argparse
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=2);p.add_argument('--smoke',action='store_true');args_cli=p.parse_args()
from experiment_gpu import claim,ROOT,PROJECT
guard=claim(args_cli.gpu,'E4_smoke' if args_cli.smoke else 'E4',9500,.28)
import ast,json,time,sys,hashlib,pickle,random,math,csv
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.cluster import DBSCAN as RealDBSCAN
from correction_metrics import evaluate,audit
sys.path.insert(0,str(ROOT/'vendor/NoiseCluster/common'))
from ResNet import ResNet34
sys.path.insert(0,str(ROOT/'vendor/Multicore-TSNE-master'))
sys.path.insert(0,str(ROOT/'vendor/python'))
from MulticoreTSNE import MulticoreTSNE
out=ROOT/'results'/('E4_smoke' if args_cli.smoke else 'E4');out.mkdir(parents=True,exist_ok=True)
if (out/'protocol.json').exists():raise RuntimeError('Output exists; no overwrite')
seed=42;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark=True
base=Path('/home/zfj/dataset/cifar-100-python')
with (base/'train').open('rb') as f:data=pickle.load(f,encoding='bytes')
with (base/'meta').open('rb') as f:meta=pickle.load(f,encoding='bytes')
pixels=data[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
clean=np.array(data[b'fine_labels']);names=[s.decode() for s in meta[b'fine_label_names']]
noise_path=base/'noise_file/cifar100_idn_0.6';noisy=np.array(json.loads(noise_path.read_text()))
dino_path=PROJECT/'saved_features/cifar100_features_no_aug.pth'
dino=torch.load(dino_path,map_location='cpu',weights_only=False)
assert np.array_equal(clean,dino['labels'].numpy()) and len(clean)==len(noisy)==50000
ndc=audit(clean,noisy,names)
expected=json.loads(Path('/home/zfj/projects/paper1/TNDC-main/results/ndc_classes_cifar100_idn_0.6_seed42.json').read_text())
assert ndc['ndc_ids']==expected['ndc_classes']
tndc_path=PROJECT/'tndc_outputs/dino_mod_labels_cifar100_idn_0.6_seed42_R42_default_N5_tau0.4.json'
tndc=np.array(json.loads(tndc_path.read_text()));assert len(tndc)==50000
source=ROOT/'vendor/NoiseCluster/NoiseCluster.py'
protocol=dict(dataset='CIFAR100',samples=50000,seed=seed,noise='existing IDN0.6; no regeneration',noise_sha256=hashlib.sha256(noise_path.read_bytes()).hexdigest(),dino_sha256=hashlib.sha256(dino_path.read_bytes()).hexdigest(),tndc_output=str(tndc_path),tndc_sha256=hashlib.sha256(tndc_path.read_bytes()).hexdigest(),noisecluster_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_url='https://github.com/tmllab/2023_NeurIPS_SDN',feature_training=dict(backbone='official CIFAR ResNet34',pretrained=False,epochs_before_correction=80,batch_size=128,lr=.02,momentum=.9,weight_decay=.0005,cosine_Tmax=300,cosine_eta_min=.0002,augmentation='RandomCrop32 padding4, RandomHorizontalFlip, Normalize(.507,.487,.441)/(.267,.256,.276)',loss='CrossEntropy'),clustering=dict(tsne='MulticoreTSNE locally built; exact upstream defaults, random_state0,4threads',eps=.02,min_samples=100,close_point=20),adaptations=['100 classes instead of official 20-class superclass SDN experiment','All 50000 shared training images, no original 90/10 train split','Report correction stage only; no claim of complete 300-epoch downstream method','Second variant uses the exact saved DINOv2 features used by TNDC'],clean_labels_used_for='post hoc metrics and feature/label alignment only',guard=guard,smoke=args_cli.smoke)
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));(out/'noise_audit.json').write_text(json.dumps(ndc,indent=2))
train_tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize((.507,.487,.441),(.267,.256,.276))])
eval_tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.507,.487,.441),(.267,.256,.276))])
class CIFAR(Dataset):
 def __init__(self,training):self.tf=train_tf if training else eval_tf;self.n=512 if args_cli.smoke else len(pixels)
 def __len__(self):return self.n
 def __getitem__(self,i):return self.tf(Image.fromarray(pixels[i])),int(noisy[i])
train=DataLoader(CIFAR(True),batch_size=128,shuffle=True,num_workers=4,pin_memory=True,drop_last=True,generator=torch.Generator().manual_seed(seed))
test=DataLoader(CIFAR(False),batch_size=256,shuffle=False,num_workers=4,pin_memory=True)
model=ResNet34(num_classes=100).cuda()
optimizer=torch.optim.SGD(model.parameters(),lr=.02,momentum=.9,weight_decay=5e-4)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,300,.0002)
start=time.time();history=[]
for epoch in range(1 if args_cli.smoke else 80):
 model.train();loss_sum=0.;n=0;epoch_start=time.time()
 for x,y in train:
  x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True)
  loss=nn.functional.cross_entropy(model(x),y);loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(x);n+=len(x)
 scheduler.step();row=dict(epoch=epoch+1,loss=loss_sum/n,seconds=time.time()-epoch_start,lr=optimizer.param_groups[0]['lr'])
 history.append(row);(out/'feature_training.json').write_text(json.dumps(history,indent=2))
 if (epoch+1)%10==0:torch.save(dict(epoch=epoch+1,model=model.state_dict(),optimizer=optimizer.state_dict()),out/'latest_feature_checkpoint.pt')
 print('FEATURE_TRAIN',json.dumps(row),flush=True)
model.linear=nn.Identity();model.eval();features=[]
with torch.no_grad():
 for x,y in test:features.append(model(x.cuda(non_blocking=True)).cpu())
trained=torch.cat(features).numpy();np.save(out/'trained_features.npy',trained)
del model,optimizer,scheduler;torch.cuda.empty_cache()
if args_cli.smoke:
 embedding=MulticoreTSNE(random_state=0,n_jobs=2,n_iter=300).fit_transform(trained)
 assert embedding.shape==(512,2) and np.isfinite(embedding).all()
 (out/'result.json').write_text(json.dumps(dict(status='smoke_passed',features=list(trained.shape),peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)))
 print('SMOKE_PASSED',flush=True);raise SystemExit(0)

# Execute the two correction functions from official source unchanged.
tree=ast.parse(source.read_text());parts=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['calculate_eucli_dis','scan_correct_subclass']]
args=SimpleNamespace(num_classes=100)
cluster_labels=[]
class DBSCAN:
 def __init__(self,*a,**kw):self.base=RealDBSCAN(*a,**kw)
 def fit(self,x):
  self.base.fit(x);self.labels_=self.base.labels_;cluster_labels.append(self.labels_.copy());return self
exec(compile(ast.Module(body=parts,type_ignores=[]),str(source),'exec'),globals())
predictions={'Original':noisy,'TNDC':tndc};retained={}
for label,feats in [('NoiseCluster_trained',trained),('NoiseCluster_DINO_fixed',dino['features'].numpy())]:
 begin=time.time();print('TSNE_START',label,flush=True)
 embedding=MulticoreTSNE(n_components=2,random_state=0,n_jobs=4,verbose=1).fit_transform(feats)
 span=embedding.max(0)-embedding.min(0);assert (span>0).all() and np.isfinite(embedding).all()
 embedding=(embedding-embedding.min(0))/span;np.save(out/(label+'_tsne.npy'),embedding)
 cluster_labels.clear()
 confident,unconfident,pred=scan_correct_subclass(embedding,.02,100,feats,noisy,20)
 mask=np.zeros(len(clean),bool);mask[confident]=True
 predictions[label]=pred;retained[label]=mask;np.savez_compressed(out/(label+'_predictions.npz'),labels=pred,retained=mask)
 rows=[]
 for c,labels in enumerate(cluster_labels):
  ids=np.flatnonzero(noisy==c);valid=[i for i in np.unique(labels) if i>=0]
  largest=max(valid,key=lambda i:np.sum(labels==i)) if valid else None
  for cid in np.unique(labels):
   members=ids[labels==cid];counts=np.bincount(clean[members],minlength=100);dominant=np.flatnonzero(counts==counts.max())
   rows.append(dict(observed_class=c,cluster=int(cid),size=len(members),largest=bool(cid==largest),dominant_true_classes=dominant.tolist(),target_proportion=float((clean[members]==c).mean()),post_labels=np.unique(pred[members]).tolist(),ndc=bool(c in ndc['ndc_ids'])))
 (out/(label+'_clusters.json')).write_text(json.dumps(rows,indent=2))
 summary=evaluate(out,clean,noisy,predictions,names,retained)
 print('CORRECTION_FINISHED',label,'seconds',time.time()-begin,flush=True)
(out/'result.json').write_text(json.dumps(dict(status='complete',elapsed_hours=(time.time()-start)/3600,groups=summary['groups'],scope='Correction-stage comparison; trained-feature and fixed-feature variants reported separately'),indent=2))
print('E4_COMPLETE',flush=True)
