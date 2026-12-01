"""Offline full-pool Clothing1M DLD paired experiment. No test-based selection."""
import os,sys,json,time,csv,random,hashlib,subprocess,argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
p=argparse.ArgumentParser();p.add_argument('stage',choices=['pilot','prepare','train']);p.add_argument('--gpu',type=int,required=True);p.add_argument('--arm',choices=['original','tndc10'],default='original');p.add_argument('--batch',type=int,default=32);p.add_argument('--epochs',type=int,default=80)
a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
BASE=Path('/home/zfj/projects/paper1/TNDC-main');REV=BASE/'revision4_20261013';OUT=REV/'dld_clothing_pair80_20261111';OUT.mkdir(exist_ok=True)
def dump(x,path):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,path)
def resources():
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True);total=0;owners=[]
 for line in raw.splitlines():
  pid,mem=line.split(',');user=subprocess.run(['ps','-o','user=','-p',pid.strip()],capture_output=True,text=True).stdout.strip()
  if user=='zfj':total+=int(mem)
  owners.append([int(pid),user,int(mem)])
 return total,owners
def guard(start=False):
 total,owners=resources();hour=datetime.now(ZoneInfo('Asia/Shanghai')).hour
 if 8<=hour<22 and total+(11000 if start else 0)>48*1024:raise RuntimeError('WAIT_ZFJ_DAY_MEMORY_BUDGET')
 if start:
  free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
  if free<12000:raise RuntimeError('WAIT_GPU_FREE_MEMORY')
  dump(dict(zfj_mib=total,owners=owners,gpu=a.gpu,free_mib=free),OUT/f'gpu_audit_{a.stage}_{a.arm}.json')
guard(True)
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms,models
from PIL import Image
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.45)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
sys.path.insert(0,str(BASE/'5_DLD'))
from utils.ResNet_for_CC import CC_model
import utils.ResNet_for_224 as resnet_l
from utils.directional_diffusion_model import DirectionalConditionalModel,DirectionalDiffusion
from utils.ws_augmentation import TransformFixMatchCloth
from utils.learning import adjust_learning_rate
from utils.pre_correction import KL_label_distribution,gmm_binary_split,sample_labels,precorrect_labels_in_two_view
W=Path('/home/zfj/.cache/torch/hub/checkpoints/resnet50-19c8e357.pth');assert W.is_file()
resnet_l.load_state_dict_from_url=lambda *args,**kwargs:torch.load(W,map_location='cpu',weights_only=False)
def seed(s):random.seed(s);np.random.seed(s%(2**32));torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def cc_model():
 factory=models.resnet50;models.resnet50=lambda *args,**kw:factory(weights=None)
 try:cc=CC_model()
 finally:models.resnet50=factory
 ck=REV/'inputs/LRA_clothing/CC_net.pt';assert hashlib.sha256(ck.read_bytes()).hexdigest()=='b61ad39bb8f2872cff371265b3ad4ecbf9c5a201d64225f92d6bcc937d9e112b'
 cc.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False));return cc.cuda().eval().requires_grad_(False)
manifest=REV/'results/E3_ratio10_warm5/full1m_manifest.csv'
with manifest.open() as f:rows=list(csv.DictReader(f))
paths=[r['relative_path'] for r in rows];original=np.array([int(r['original_label']) for r in rows]);corrected=np.array([int(r['tndc_label']) for r in rows]);del rows
assert len(paths)==1000000 and len(set(paths))==1000000 and int((original!=corrected).sum())==41726
DATA=Path('/home/zfj/dataset/clothing1M');N=len(paths)
tf=TransformFixMatchCloth((.6959,.6537,.6371),(.3113,.3192,.3214),2,10)
ev=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.6959,.6537,.6371),(.3113,.3192,.3214))])
class Images(Dataset):
 def __init__(self,paths,ix=None,epoch=0,dual=False):self.paths=paths;self.ix=np.arange(len(paths)) if ix is None else ix;self.epoch=epoch;self.dual=dual
 def __len__(self):return len(self.ix)
 def __getitem__(self,j):
  i=int(self.ix[j]);s=42+self.epoch*1000003+i;random.seed(s);np.random.seed(s%(2**32));torch.manual_seed(s)
  with Image.open(DATA/self.paths[i]) as im:
   im=im.convert('RGB')
   return (tf.weak(im),tf.strong(im),i) if self.dual else (ev(im),i)
def loader(ds,batch=None):return DataLoader(ds,batch_size=batch or a.batch,shuffle=False,num_workers=4,pin_memory=True)
def split(name):
 labels={k:int(v) for k,v in (line.rsplit(' ',1) for line in (DATA/'clean_label_kv.txt').read_text().splitlines())};keys=(DATA/f'clean_{name}_key_list.txt').read_text().splitlines()
 return [k.removeprefix('images/') for k in keys],np.array([labels[k] for k in keys])
def new_model(cc):
 seed(42);m=DirectionalConditionalModel(1000,y_dim=14,fp_dim=128,feature_dim=1024,guidance=True,num_models=2,encoder_type='resnet50_l',objective='pred_res_noise').cuda()
 return DirectionalDiffusion(m,cc,num_models=2,num_timesteps=1000,n_class=14,fp_dim=128,device='cuda',feature_dim=1024,encoder_type='resnet50_l',objective='pred_res_noise',sampling_timesteps=10,condition=True,convert_to_ddim=False,sum_scale=1.,ddim_sampling_eta=0.,beta_schedule='cosine').cuda()
def check_equivalence():
 from utils.pre_correction import label_distribution,get_loss_weights
 seed(9527);bank=torch.randn(1024,128,device='cuda');labs=torch.randint(0,14,(1024,),device='cuda');q=bank[:32]
 norm=bank/bank.norm(dim=1,keepdim=True);v,ix=(norm[:32]@norm.T).topk(50);w=1/(v+1e-6);w/=w.sum(1,keepdim=True)
 cached=(torch.nn.functional.one_hot(labs[ix],14).float()*w[:,:,None]).sum(1)
 _,ref=label_distribution(q,labs[:32],bank,labs,k=50,n_class=14)
 assert torch.allclose(cached,ref,atol=1e-6)
 ds=(q.square().sum(1,keepdim=True)+bank.square().sum(1)[None]-2*q@bank.T).clamp_min(0);idx=ds.topk(50,largest=False).indices
 assert torch.equal(idx,torch.cdist(q,bank).topk(50,largest=False).indices)
 seed(998);reference_weights=get_loss_weights(q,labs[:32],bank,labs,k=50,n_class=14)
 seed(998);nl=torch.cat([labs[idx],labs[:32,None]],1);sampled=nl[torch.arange(32),torch.randint(0,51,(32,))];freq=(nl==sampled[:,None]).sum(1).float()
 assert torch.allclose(freq/freq.sum(),reference_weights,atol=1e-7)
 del bank,labs,q,norm,ds;torch.cuda.empty_cache()
 print('EXACT_CACHE_EQUIVALENCE_PASSED',flush=True)
def objectives(net,x,fp,y,w,step):
 seed(420000+step);n=len(x);t=torch.randint(0,1000,(n//2+1,),device='cuda');t=torch.cat([t,999-t])[:n]
 pred,target=net.forward_t(torch.zeros_like(y),y,x,t,fp)
 return [torch.matmul(w,(u-v).square()).mean() for u,v in zip(pred,target)]
def evaluate(net,records,ys,emb,save=None):
 net.model.eval();preds=[];start=time.time()
 with torch.no_grad():
  for x,ix in loader(Images(records),64):
   x=x.cuda();fp=torch.as_tensor(np.array(emb[ix.numpy()]),device='cuda');branches=[net.model0.diffusion_encoder,net.model1.diffusion_encoder]
   # Cache each trainable encoder once per evaluation image; identical eval output at all diffusion steps.
   features=[branch(x) for branch in branches];old=[branch.forward for branch in branches]
   try:
    for branch,feat in zip(branches,features):branch.forward=lambda x,f=feat:f
    pred=net.ddim_sample(x,y_input=0,fp_x=fp,stochastic=False).argmax(1).cpu().numpy()
   finally:
    for branch,fn in zip(branches,old):branch.forward=fn
   preds.extend(pred.tolist())
 if save:np.savez_compressed(save,predictions=np.array(preds),targets=ys,paths=np.array(records))
 return float((np.array(preds)==ys).mean()*100),time.time()-start
def pilot():
 cc=cc_model();start=time.time();xw=[];xs=[];fw=[];fs=[]
 for w,s,ix in loader(Images(paths,np.arange(512),dual=True),64):
  with torch.no_grad():fw.append(cc(w.cuda()).cpu());fs.append(cc(s.cuda()).cpu())
  if isinstance(xw,list):xw=w[:a.batch].cuda();xs=s[:a.batch].cuda()
 torch.cuda.synchronize();ext=time.time()-start;bw=torch.cat(fw).cuda();bs=torch.cat(fs).cuda();labels=torch.as_tensor(original[:512],device='cuda')
 seed(555);out=precorrect_labels_in_two_view(bw[:a.batch],bs[:a.batch],labels[:a.batch],bw,bs,labels,k=50,n_class=14,use_cosine_similarity=True,to_single_label=False)
 y,_,w,_,_,g=out;assert torch.isfinite(y).all() and torch.isfinite(g).all();x=(1-g[:,None,None,None])*xw+g[:,None,None,None]*xs
 net=new_model(cc);opts=[torch.optim.Adam(b.parameters(),lr=.0001) for b in [net.model0,net.model1]];times=[]
 for step in range(16):
  torch.cuda.synchronize();t=time.time()
  for opt in opts:opt.zero_grad()
  losses=objectives(net,x,bw[:a.batch],y,w,step)
  for loss in losses:loss.backward()
  for branch,opt in zip([net.model0,net.model1],opts):torch.nn.utils.clip_grad_norm_(branch.parameters(),1.);opt.step()
  torch.cuda.synchronize();times.append(time.time()-t)
 vp,vy=split('val');vp=vp[:256];vy=vy[:256];ef=[]
 with torch.no_grad():
  for xx,ix in loader(Images(vp),64):ef.append(cc(xx.cuda()).cpu().numpy())
 _,et=evaluate(net,vp,vy,np.concatenate(ef))
 report=dict(batch=a.batch,dual_feature_seconds_per_image=ext/512,train_step_seconds=float(np.median(times[4:])),validation_seconds_per_image=et/256,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,epoch_sample_count=140000,planned_epochs=a.epochs)
 dump(report,OUT/'pilot.json');print(json.dumps(report),flush=True)
def prepare():
 check_equivalence();cc=cc_model();cache=OUT/'cache';cache.mkdir(exist_ok=True);start=time.time();progress=cache/'features_progress.json';done=json.loads(progress.read_text())['done'] if progress.exists() else 0
 arrays=[np.lib.format.open_memmap(cache/f'{v}.npy',mode='r+' if (cache/f'{v}.npy').exists() else 'w+',dtype=np.float32,shape=(N,128)) for v in ['weak','strong']]
 for w,s,ix in loader(Images(paths,np.arange(done,N),dual=True),96):
  with torch.no_grad():
   for data,arr in zip([w,s],arrays):arr[ix.numpy()]=cc(data.cuda()).cpu().numpy()
  count=int(ix[-1])+1
  if count%3072<96 or count==N:
   for arr in arrays:arr.flush()
   dump(dict(done=count,total=N,seconds=time.time()-start),progress);print(json.dumps(dict(stage='features',done=count,total=N,seconds=time.time()-start)),flush=True);guard()
 for splitname in ['val','test']:
  dest=cache/f'{splitname}.npy'
  if dest.exists():continue
  pp,yy=split(splitname);emb=[]
  with torch.no_grad():
   for x,ix in loader(Images(pp),96):emb.append(cc(x.cuda()).cpu().numpy())
  np.save(dest,np.concatenate(emb))
 del arrays,cc;torch.cuda.empty_cache()
 labels=torch.as_tensor(original,device='cuda')
 for view in ['weak','strong']:
  features=torch.from_numpy(np.load(cache/f'{view}.npy')).cuda();normalized=features/features.norm(dim=1,keepdim=True);norm2=features.square().sum(1);progress=cache/f'{view}_knn_progress.json';done=json.loads(progress.read_text())['done'] if progress.exists() else 0
  dist=np.lib.format.open_memmap(cache/f'{view}_dist.npy',mode='r+' if (cache/f'{view}_dist.npy').exists() else 'w+',dtype=np.float32,shape=(N,14))
  nl=np.lib.format.open_memmap(cache/f'{view}_neighbor_labels.npy',mode='r+' if (cache/f'{view}_neighbor_labels.npy').exists() else 'w+',dtype=np.int16,shape=(N,50))
  begin=time.time()
  for i in range(done,N,128):
   j=min(i+128,N);q=features[i:j];sim=normalized[i:j]@normalized.T;v,idx=sim.topk(50,largest=True);del sim
   weights=1/(v+1e-6);weights/=weights.sum(1,keepdim=True)
   d=(torch.nn.functional.one_hot(labels[idx],14).float()*weights[:,:,None]).sum(1);dist[i:j]=d.cpu().numpy()
   # Full exact squared L2 ranking; only neighbor labels are used by official loss weights.
   dis=(q.square().sum(1,keepdim=True)+norm2[None]-2*q@features.T).clamp_min_(0);ids=dis.topk(50,largest=False).indices;del dis
   nl[i:j]=labels[ids].cpu().numpy()
   if j%4096<128 or j==N:
    dist.flush();nl.flush();dump(dict(done=j,total=N,seconds=time.time()-begin),progress);print(json.dumps(dict(stage=view+'_knn',done=j,total=N,seconds=time.time()-begin)),flush=True);guard()
  del features,normalized,norm2,dist,nl;torch.cuda.empty_cache()
 dump(dict(status='complete',n=N,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()),OUT/'prepared.json')
def train():
 assert (OUT/'prepared.json').exists();cache=OUT/'cache';dest=OUT/a.arm;dest.mkdir(exist_ok=True)
 protocol=dict(seed=42,alpha=.1,training_pool=N,sampled_per_epoch=140000,epochs=a.epochs,batch=a.batch,warmup_epochs=5,lr=.001,k=50,changed_labels=41726,arm=a.arm,selection='best validation; test only after training',replacement='TNDC hard target replaces DLD native weak target; same native image mixing and loss weights in both arms',adaptations=['full million pool instead of CC selected subset','140000 shared balanced samples per epoch','batch32 instead of256','validation-only checkpoint selection','cached exact neighbor distributions','cached evaluation encoders'],offline=True,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
 if (dest/'protocol.json').exists():assert json.loads((dest/'protocol.json').read_text())==protocol
 else:dump(protocol,dest/'protocol.json')
 bw=np.load(cache/'weak.npy',mmap_mode='r');dw=np.load(cache/'weak_dist.npy',mmap_mode='r');ds=np.load(cache/'strong_dist.npy',mmap_mode='r');nl=np.load(cache/'weak_neighbor_labels.npy',mmap_mode='r')
 cc=cc_model();net=new_model(cc);opts=[torch.optim.Adam(b.parameters(),lr=.0001) for b in [net.model0,net.model1]]
 initial=hashlib.sha256()
 for name,tensor in net.model.state_dict().items():initial.update(name.encode());initial.update(tensor.detach().cpu().numpy().tobytes())
 dump(dict(sha256=initial.hexdigest()),dest/'initialization.json')
 history=[];best=-1;start_epoch=0;best_state=None;best_epoch=None
 # User explicitly requested no model checkpoints on disk. Retain best weights only in CPU RAM.
 if (dest/'history.json').exists():
  os.replace(dest/'history.json',dest/f'history_interrupted_{time.time_ns()}.json')
 vp,vy=split('val');ve=np.load(cache/'val.npy');groups=[np.flatnonzero(original==c) for c in range(14)]
 for epoch in range(start_epoch,a.epochs):
  guard();rng=np.random.default_rng(42+epoch);indices=np.concatenate([rng.choice(g,10000,replace=False) for g in groups]);rng.shuffle(indices);sampling=hashlib.sha256(indices.tobytes()).hexdigest();net.model.train();beg=time.time();loss_total=0;steps=0
  for step,(xw,xs,ix) in enumerate(loader(Images(paths,indices,epoch+1,True))):
   ids=ix.numpy();wdis=torch.tensor(np.array(dw[ids]),device='cuda');sdis=torch.tensor(np.array(ds[ids]),device='cuda');yy=torch.tensor(original[ids],device='cuda');kl=KL_label_distribution(wdis,sdis);gamma=(kl-kl.min())/(kl.max()-kl.min()).clamp_min(1e-12)
   low,high=gmm_binary_split(kl);target=sample_labels(wdis,yy,wdis.argmax(1),low,high,False) if a.arm=='original' else torch.nn.functional.one_hot(torch.tensor(corrected[ids],device='cuda'),14).float()
   seed(700000+epoch*10000+step);neigh=torch.cat([torch.tensor(np.array(nl[ids]),device='cuda',dtype=torch.long),yy[:,None]],1);sampled=neigh[torch.arange(len(ids),device='cuda'),torch.randint(0,51,(len(ids),))];freq=(neigh==sampled[:,None]).sum(1).float();weights=freq/freq.sum()
   x=(1-gamma[:,None,None,None])*xw.cuda()+gamma[:,None,None,None]*xs.cuda();fp=torch.tensor(np.array(bw[ids]),device='cuda')
   for opt in opts:adjust_learning_rate(opt,epoch+step/((len(indices)+a.batch-1)//a.batch),warmup_epochs=5,n_epochs=a.epochs,lr_input=.001);opt.zero_grad()
   losses=objectives(net,x,fp,target,weights,epoch*10000+step)
   assert all(torch.isfinite(v) for v in losses),'Nonfinite training loss'
   for loss in losses:loss.backward()
   for branch,opt in zip([net.model0,net.model1],opts):torch.nn.utils.clip_grad_norm_(branch.parameters(),1.);opt.step()
   loss_total+=sum(float(v.detach()) for v in losses);steps+=1
   if step%200==0:print(json.dumps(dict(stage='train',arm=a.arm,epoch=epoch+1,step=step,seconds=time.time()-beg)),flush=True);guard()
  train_seconds=time.time()-beg;acc,eval_seconds=evaluate(net,vp,vy,ve);record=dict(epoch=epoch+1,val_accuracy=acc,loss=loss_total/steps,train_seconds=train_seconds,eval_seconds=eval_seconds,sampling_sha256=sampling);history.append(record)
  if acc>best:
   best=acc;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in net.model.state_dict().items()}
  dump(history,dest/'history.json');dump(dict(epoch=epoch+1,best_epoch=best_epoch,best_val_accuracy=best,model_storage='CPU RAM only; no disk checkpoints'),dest/'status.json');print(json.dumps(record),flush=True)
 net.model.load_state_dict(best_state);tp,ty=split('test');acc,sec=evaluate(net,tp,ty,np.load(cache/'test.npy'),dest/'test_predictions.npz');dump(dict(arm=a.arm,best_epoch=best_epoch,val_accuracy=best,test_accuracy=acc,test_n=len(ty),epochs=a.epochs),dest/'final.json')
if __name__=='__main__':
 {'pilot':pilot,'prepare':prepare,'train':train}[a.stage]()
