"""Paired downstream training, offline only. Original author components retained."""
import os,sys,json,time,random,copy,math,argparse,signal
from common import *
p=argparse.ArgumentParser();p.add_argument('--method',choices=['VBL','DSS','FINE'],required=True);p.add_argument('--dataset',required=True);p.add_argument('--rate',type=float,required=True);p.add_argument('--condition',choices=['original','tndc','lra','dld','ot'],required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
assert os.environ.get('TNDC_DOWNSTREAM_MANAGED')=='1'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='offline')
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms as T,models
from torch.utils.data import DataLoader,Dataset
from PIL import Image
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(int(os.environ['JOB_MEMORY_MIB'])*1024**2/torch.cuda.get_device_properties(0).total_memory)
tag=f'{a.method}_{a.dataset}_idn{a.rate:.1f}_{a.condition}_s42'+('_smoke' if a.smoke else '')
out=HERE/('smokes' if a.smoke else 'results')/tag;out.mkdir(parents=True,exist_ok=True)
if (out/'result.json').exists():raise SystemExit(0)
def terminate(signum,frame):raise InterruptedError('resource pause; resume from last completed epoch')
signal.signal(signal.SIGTERM,terminate)
d=data(a.dataset,a.rate);d['provenance']['selected_condition']=a.condition;d['provenance']['selected_label_sha256']=hashlib.sha256(d[a.condition].tobytes()).hexdigest();ys=d[a.condition];k=len(d['names']);is_cifar=a.dataset.startswith('cifar')
if a.smoke:
 d['train']=d['train'][:512];ys=ys[:512];d['test']=d['test'][:256];d['test_y']=d['test_y'][:256]
seed_all(42);n=len(ys);bs=128 if is_cifar else 32
source={};l1=0.;wd=0.;warmup=0;aux={};scheduler=None
vbl=ROOT/'downstream_20261108/vendor/variation-bounded-loss-main';fine=ROOT/'downstream_20261108/vendor/FINE-main'
if a.method=='VBL':
 lm=module('vbl_losses',vbl/'losses.py');vm=module('vbl_models',vbl/'models.py')
 if a.dataset=='cifar10':
  model=vm.CNN(type='cifar10');epochs=120;lr=.01;l1=5e-5;criterion=lm.NCEandVCE(alpha=1,beta=10,a=4)
 elif a.dataset=='cifar100':
  model=vm.ResNet34(num_classes=k);epochs=200;lr=.1;l1=5e-6;criterion=lm.NCEandVCE(alpha=5,beta=1,a=.4)
 else:
  model=models.resnet18(weights=None);weight=Path('/home/zfj/NewEra/Models/torchvision/resnet18-f37072fd.pth');model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));model.fc=nn.Linear(model.fc.in_features,k)
  epochs=50;lr=.01;l1=5e-6;criterion=lm.NCEandVCE(alpha=5,beta=1,a=.4);source['pretrained_weight_sha256']=sha(weight)
 if is_cifar:train_tf,test_tf=module('vbl_tf',vbl/'datasets/transformers.py').get_transforms(a.dataset)
 source.update(author='https://github.com/cswjl/variation-bounded-loss',loss_sha256=sha(vbl/'losses.py'),model_sha256=sha(vbl/'models.py'),variant='NCEandVCE',config='Author CIFAR defaults. New image datasets: preregistered ResNet18 ImageNet pretrained, 224 input, 50 epochs, CIFAR100 loss/L1 settings transferred without tuning.')
elif a.method=='DSS':
 src=ROOT/'vendor/DSS-main';selector_module=module('dss_selector',src/'model/SampleSelector.py')
 model=models.resnet18(weights=None);weight=Path('/home/zfj/NewEra/Models/torchvision/resnet18-f37072fd.pth');model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));model.fc=nn.Linear(model.fc.in_features,k)
 epochs=50;warmup=10;lr=.01;wd=.001
 from types import SimpleNamespace
 cfg=SimpleNamespace(device='cuda',n_samples=n,num_classes=k,n_epoch=epochs,alpha=.1,MDA=True,prior_decay=.99)
 aux['selector']=selector_module.DSS(cfg,torch.tensor(ys),torch.tensor(ys));aux['mask']=torch.ones(n,dtype=torch.bool,device='cuda');aux['ignore']=torch.zeros(n,k,dtype=torch.bool,device='cuda')
 source.update(author='https://github.com/Aliinton/DSS',selector_sha256=sha(src/'model/SampleSelector.py'),variant='BASE + MDA + CCS, unchanged author selector',pretrained_weight_sha256=sha(weight),config='New-domain extension: ResNet18 pretrained, 224 input, 50 epochs, 10 warmup, lr .01, milestone30; selector defaults preserved.')
else:
 sys.path.insert(0,str(fine));model=module('fine_cnn',fine/'model/SevenCNN.py').CNN(n_outputs=k)
 scsm=module('fine_scs',fine/'utils/SCS.py');scrm=module('fine_scr',fine/'utils/SCR.py');emam=module('fine_ema',fine/'utils/ema.py');floss=module('fine_loss',fine/'utils/loss.py')
 from types import SimpleNamespace
 cfg=SimpleNamespace(use_quantile=True,clip_thresh=True)
 epochs=300;warmup=150;lr=.005;wd=5e-4
 aux['scs']=scsm.SCS(num_classes=k,momentum=.95);aux['scr']=scrm.SCR(num_classes=k,momentum=.85)
 mean,std=(.485,.456,.406),(.229,.224,.225)
 train_tf=T.Compose([T.RandomCrop(32,padding=4),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
 from randaugment import CIFAR10Policy
 strong_tf=T.Compose([T.RandomCrop(32,padding=4),T.RandomHorizontalFlip(),CIFAR10Policy(),T.ToTensor(),T.Normalize(mean,std)])
 test_tf=T.Compose([T.ToTensor(),T.Normalize(mean,std)])
 source.update(author='https://github.com/shengmengmeng/FINE',variant='SED + FINE',source_hashes={f:sha(fine/f) for f in ['SED_FINE.py','model/SevenCNN.py','utils/SCS.py','utils/SCR.py','utils/ema.py','utils/loss.py']},config='IDN extension: author asymmetric40 config transferred to both IDN40/60 and CIFAR10/100; 300epochs,150warmup,.05warmup LR,.005 main LR, cosine170 to300 ending .00005; alpha1 beta.1 gamma.004 EMA.99. Author CNN,SCS,SCR,EMA,negative loss and CIFAR10Policy retained.',adaptations='Same supplied labels. Vectorized membership equivalent to author loop. Empty subsets contribute zero, preventing NaN. Training ground truth never used.')
if not is_cifar:
 mean,std=(.485,.456,.406),(.229,.224,.225)
 train_tf=T.Compose([T.RandomResizedCrop(224),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
 test_tf=T.Compose([T.Resize(256),T.CenterCrop(224),T.ToTensor(),T.Normalize(mean,std)])
if a.smoke:epochs=3;warmup=2 if a.method=='DSS' else 1
model=model.cuda()
if a.method=='FINE':
 aux['ema_model']=copy.deepcopy(model);aux['ema']=emam.EMA(aux['ema_model'],alpha=.99);aux['ema'].apply_shadow(aux['ema_model'])
opt=torch.optim.SGD(model.parameters(),lr=lr,momentum=.9,weight_decay=wd,nesterov=a.method=='FINE')
if a.method=='VBL':scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=0)
if a.method=='DSS':scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[30],gamma=.1)
def weights_hash():
 h=hashlib.sha256()
 for name,v in model.state_dict().items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
protocol=dict(method=a.method,dataset=a.dataset,rate=a.rate,condition=a.condition,seed=42,n_train=n,n_test=len(d['test_y']),classes=k,epochs=epochs,warmup=warmup,batch_size=bs,lr=lr,l1=l1,l2=wd,precision='float32',source=source,inputs=d['provenance'],initial_weights_sha256=weights_hash(),runner_sha256=sha(__file__),primary_metric='Final test top1 for VBL, last10 test top1 mean for DSS/FINE; report both final and last10 for all',test_policy='Fixed independent test set; never used to select epoch, tune settings, construct prototypes or correct labels.',scope='Downstream classification, retain all training images; labels only replaced; no additional open-set deletion',smoke=a.smoke)
reference=ROOT/'downstream_20261108'/'results'/f'{a.method}_{a.dataset}_idn{a.rate:.1f}_original_s42'
if not a.smoke:
 ref=json.loads((reference/'protocol.json').read_text())
 for key in ['initial_weights_sha256','epochs','warmup','batch_size','lr','l1','l2','n_train','n_test','classes','precision']:
  assert protocol[key]==ref[key],f'Original-run mismatch: {key}'
 for key in ['train_manifest_sha256','noisy_sha256','test_manifest_sha256']:
  assert protocol['inputs'][key]==ref['inputs'][key]
if (out/'protocol.json').exists():
 previous=json.loads((out/'protocol.json').read_text())
 assert previous==protocol,'Protocol changed on resume; refusing mixed results'
else:save(out/'protocol.json',protocol)
class Samples(Dataset):
 def __init__(self,x,y,tf,strong=None):self.x=x;self.y=y;self.tf=tf;self.strong=strong
 def __len__(self):return len(self.y)
 def __getitem__(self,i):
  x=self.x[i]
  if isinstance(x,str):
   with Image.open(x) as im:im=im.convert('RGB')
  else:im=Image.fromarray(x)
  weak=self.tf(im)
  if self.strong is not None:return weak,self.strong(im),int(self.y[i]),i
  return weak,int(self.y[i]),i
seed_all(42);gen=torch.Generator().manual_seed(42)
loader=DataLoader(Samples(d['train'],ys,train_tf,strong_tf if a.method=='FINE' else None),batch_size=bs,shuffle=True,generator=gen,num_workers=2,pin_memory=True,persistent_workers=False)
testloader=DataLoader(Samples(d['test'],d['test_y'],test_tf),batch_size=bs,num_workers=2,pin_memory=True)
history=[];start_epoch=0;previous_elapsed=0.;ckpath=out/'resume.pth'
assert not (out/'history.json').exists(), 'Do not overwrite interrupted numerical history'
start=time.time()
def logits(x,net=None):
 z=(net or model)(x);return z['logits'] if isinstance(z,dict) else z
@torch.no_grad()
def evaluate():
 model.eval();correct=total=0
 for x,y,_ in testloader:
  z=logits(x.cuda());assert torch.isfinite(z).all();correct+=int((z.argmax(1).cpu()==y).sum());total+=len(y)
 return 100*correct/total
def memory_guard():
 import subprocess,pwd
 from datetime import datetime
 from zoneinfo import ZoneInfo
 hour=datetime.now(ZoneInfo('Asia/Shanghai')).hour
 if not 8<=hour<22:return
 total=0
 for row in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
  pid,mem=row.split(',')
  try:owner=pwd.getpwuid(Path('/proc',pid.strip()).stat().st_uid).pw_name
  except FileNotFoundError:continue
  if owner=='zfj':total+=int(mem)
 if total>48000:raise RuntimeError('Daytime zfj memory cap exceeded; stop this new worker only')

for epoch in range(start_epoch,epochs):
 memory_guard()
 t=time.time();model.train();total_loss=0.;count=0
 if a.method=='FINE':
  current_lr=.05 if epoch<warmup else (.005 if epoch<170 else (.005-.00005)*.5*(1+math.cos((epoch-170)/130*math.pi))+.00005)
  for g in opt.param_groups:g['lr']=current_lr
  if epoch>=warmup:
   # Preserve author behavior: both networks stay in training mode during selection.
   probs=torch.zeros(n,k,device='cuda');probs_ema=torch.zeros_like(probs)
   with torch.no_grad():
    for x,xs,y,idx in loader:
     x=x.cuda();probs[idx]=logits(x).softmax(-1);probs_ema[idx]=logits(x,aux['ema_model']).softmax(-1)
   clean_idx,_=aux['scs'].forward(cfg,probs,torch.tensor(ys,device='cuda'));clean_mask=torch.zeros(n,dtype=torch.bool,device='cuda');clean_mask[clean_idx.flatten()]=True
   sample_weights=aux['scr'].forward(probs_ema);pseudo=probs_ema.argmax(-1);del probs,probs_ema
 for step,batch in enumerate(loader):
  if step%100==0:memory_guard()
  if a.method=='FINE':x,xs,y,idx=batch;xs=xs.cuda()
  else:x,y,idx=batch
  if epoch==0 and step==0:
   first=dict(indices=idx.tolist(),images_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
   if not a.smoke:assert first==json.loads((reference/'first_batch.json').read_text()),'Pairing differs from existing result'
   save(out/'first_batch.json',first)
  x=x.cuda();y=y.cuda();idx=idx.cuda();opt.zero_grad(set_to_none=True);z=logits(x)
  if a.method=='VBL':
   loss=criterion(z,y)
   if l1:loss=loss+l1*sum(v.abs().sum() for v in model.parameters())
  elif a.method=='DSS':
   aux['selector'].update(idx,z.softmax(-1).detach(),epoch)
   z=z.masked_fill(aux['ignore'][idx],-torch.inf);losses=F.cross_entropy(z,y,reduction='none');loss=torch.where(aux['mask'][idx],losses,torch.zeros_like(losses)).mean()
  elif epoch<warmup:
   q=z.clamp(min=1e-12).softmax(-1);loss=F.cross_entropy(z,y)+(q*q.log()).sum(-1).mean()
  else:
   zs=logits(xs);mask=clean_mask[idx];ps=pseudo[idx]
   loss=F.cross_entropy(z[mask],y[mask]) if mask.any() else z.sum()*0
   loss=loss+(F.cross_entropy(zs,ps,reduction='none')*sample_weights[idx]).mean()
   forget=(~mask)&(y!=ps)
   if forget.any():
    onehot=F.one_hot(y[forget],k).float()
    mul=-(torch.log(1.0000001-z[forget].softmax(-1))*onehot).sum(-1).mean()
    nll=floss.cross_entropy_MUL(z[forget],onehot)
    loss=loss+.1*mul+.004*nll
  assert torch.isfinite(loss),f'nonfinite loss epoch{epoch} step{step}'
  loss.backward()
  if a.method=='VBL':torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
  opt.step()
  if a.method=='FINE':aux['ema'].update_params(model);aux['ema'].apply_shadow(aux['ema_model'])
  total_loss+=float(loss.detach())*len(y);count+=len(y)
 if scheduler:scheduler.step()
 if a.method=='DSS' and epoch+1>=warmup:aux['mask'],aux['ignore']=aux['selector'].select_clean_labels(epoch)
 acc=evaluate();row=dict(epoch=epoch+1,accuracy=acc,mean_loss=total_loss/count,seconds=time.time()-t,elapsed_seconds=previous_elapsed+time.time()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
 history.append(row);save(out/'history.json',history);save(out/'progress.json',row);print('EPOCH',json.dumps(row),flush=True)
last10=float(np.mean([v['accuracy'] for v in history[-10:]]))
# User requests no saved model weights or checkpoints.
save(out/'result.json',dict(status='complete',method=a.method,dataset=a.dataset,rate=a.rate,condition=a.condition,seed=42,smoke=a.smoke,final_accuracy=history[-1]['accuracy'],last10_accuracy=last10,primary_accuracy=history[-1]['accuracy'] if a.method=='VBL' else last10,elapsed_seconds=previous_elapsed+time.time()-start,epochs=epochs,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
print('COMPLETE',tag,flush=True)
