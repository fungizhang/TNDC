"""DSS MDA+CCS rules in a fixed prompt-learning track; not full DSS or DSS+."""
import os,sys,json,time,hashlib,pwd,fcntl,subprocess,ast,random,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['clothing','cifar100n'],required=True);p.add_argument('--seed',type=int,choices=[44,45],required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();SEED=a.seed
R=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013');job=f'ce_dss_prompt_{a.dataset}_s{SEED}_20261102'+('_preflight' if a.preflight else '');O=R/'results'/job;O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,v):
 p=O/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
global_lock=json.loads(Path(__file__).with_suffix('.protocol.json').read_text())
assert sha(__file__)==global_lock['runner_sha256']
assert global_lock['dataset']==a.dataset and global_lock['seeds']==[44,45]
assert global_lock['epochs']==50 and global_lock['batch_size']==32
for filename,expected_hash in global_lock['helper_sha256'].items():
 assert sha(Path(__file__).with_name(filename))==expected_hash,(filename,'helper SHA')
assert global_lock['alpha']==.5 and global_lock['prior_decay']==.99 and global_lock['warmup_epochs']==3
lock=(O/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert pwd.getpwuid(os.getuid()).pw_name=='zfj'
assert not (O/'complete.json').exists(),'Already complete'
assert not (O/'history.json').exists(),'Partial run needs inspection; refuse silent overwrite'
rows=[[s.strip() for s in r.split(',')] for r in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()]
procs=[]
for r in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
 u,pid,m=[s.strip() for s in r.split(',')]
 try:owner=pwd.getpwuid((Path('/proc')/pid).stat().st_uid).pw_name
 except FileNotFoundError:continue
 procs.append(dict(uuid=u,pid=int(pid),owner=owner,memory=m))
gpu=next(r for r in rows if int(r[0])==a.gpu);assert int(gpu[2])>=6144,'Insufficient memory including reserve'
total_mib=float(subprocess.check_output(['nvidia-smi','-i',gpu[0],'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip());memory_cap=min(.95,(float(gpu[2])-2048)/total_mib)
os.environ.update(CUDA_VISIBLE_DEVICES=gpu[1],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
save('gpu_check.json',dict(gpu=gpu,processes=procs,pid=os.getpid(),memory_cap=memory_cap))
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from PIL import Image
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(memory_cap)
def seed(v):
 random.seed(v);np.random.seed(v);torch.manual_seed(v);torch.cuda.manual_seed_all(v)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
start=time.time()
def status(stage,**kwargs):save('status.json',dict(stage=stage,pid=os.getpid(),seed=SEED,dataset=a.dataset,gpu=int(gpu[0]),elapsed=time.time()-start,**kwargs))
if a.dataset=='clothing':
 raw=torch.load('/home/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train/clothing1m_natural_pairs_dinov2_protocol.pth',map_location='cpu',weights_only=False)
 paths=raw['image_paths'];names=list(raw['class_names']);truth=np.asarray(raw['clean_labels'],np.int64);del raw
 labels=np.load(R/'results/clothing_deep_diagnosis/existing_L_clothingnorm_centercrop_correlation.npz');noise=labels['noise'].astype(np.int64);assert np.array_equal(truth,labels['truth'])
 spfile=R/'results/clean_supervised_diagnostic_20261020/clothing1m/split.npz';sp=dict(np.load(spfile));tr,va,te=[sp[x] for x in ['train','validation','test']];groups=sp['groups']
 assert np.array_equal(truth,sp['truth']);assert [len(tr),len(va),len(te)]==[15766,3941,4930]
 for u,v in [(tr,va),(tr,te),(va,te)]:assert not set(groups[u])&set(groups[v])
 reference_path=Path(__file__).with_suffix('.reference.json')
 assert sha(reference_path)==global_lock['reference_file_sha256']
 reference_lock=json.loads(reference_path.read_text());ref_ids=np.array(reference_lock['reference_ids'],np.int64);ev=np.array(reference_lock['eval_ids'],np.int64)
 assert sha(spfile)==reference_lock['split_sha256'];input_sha256={'split':sha(spfile)}
else:
 from cifar_data import load_data,validate_split
 images,truth,noise,groups,names,input_sha256=load_data('cifar100n')
 reference_path=Path(__file__).with_name('cifar100n.split.json')
 assert sha(reference_path)==global_lock['reference_file_sha256']
 reference_lock=json.loads(reference_path.read_text())
 tr,ref_ids,ev,te=validate_split(reference_lock,truth,noise,groups,names,input_sha256)
k=len(names);assert k==(14 if a.dataset=='clothing' else 100)
sys.path.insert(0,str(R/'vendor/DeFT-main/model'));from clip import clip
weights='/home/zfj/NewEra/Models/clip/ViT-B-16.pt';assert sha(weights)=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
base,_=clip.load(weights,device='cpu',jit=False);base=base.float().cuda().eval()
for param in base.parameters():param.requires_grad_(False)
src=R/'scripts/train_extension_pair.py';node=next(n for n in ast.walk(ast.parse(src.read_text())) if isinstance(n,ast.ClassDef) and n.name=='DSPT')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'))
norm=T.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))
train_tf=T.Compose([T.RandomResizedCrop(224,scale=(.08,1.),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.ToTensor(),norm])
eval_tf=T.Compose([T.Resize(224,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor(),norm])
class Images(Dataset):
 def __init__(self,ids,tf):self.ids=ids;self.tf=tf
 def __len__(self):return len(self.ids)
 def __getitem__(self,j):
  i=int(self.ids[j])
  if a.dataset=='clothing':
   with Image.open(paths[i]) as im:x=self.tf(im.convert('RGB'))
  else:x=self.tf(Image.fromarray(images[i]))
  return x,i
assert sha(src)==reference_lock['prompt_source_sha256']
assert hashlib.sha256(ref_ids.tobytes()).hexdigest()==reference_lock['reference_sha256']
assert np.array_equal(truth[ref_ids],reference_lock['reference_labels'])
assert len(ref_ids)==16*k and len(set(groups[ref_ids]))==16*k
for sids in [tr,ev,te]:assert not set(groups[ref_ids])&set(groups[sids])
for left,right in [(tr,ev),(tr,te),(ev,te)]:assert not set(groups[left])&set(groups[right])
allids=np.r_[tr[:32],ref_ids] if a.preflight else np.r_[tr,va,te] if a.dataset=='clothing' else np.r_[tr,ref_ids,ev,te]
assert len(np.unique(allids))==len(allids)
positions=np.full(len(truth),-1,np.int64);positions[allids]=np.arange(len(allids));fs=[]
status('extract_features',done=0,total=len(allids))
with torch.no_grad():
 for x,ids in DataLoader(Images(allids,eval_tf),batch_size=32,shuffle=False,num_workers=2,pin_memory=True):
  with torch.autocast('cuda',dtype=torch.float16):f=F.normalize(base.encode_image(x.cuda()),dim=-1)
  fs.append(f.float().cpu())
features=torch.cat(fs);del fs
import copy
from types import SimpleNamespace
from torch.nn.attention import sdpa_kernel,SDPBackend
from dss_prompt_rules import DSSRules,dss_loss
from dss_prompt_official import load_official
original_text_features=DSPT.text_features
def math_text_features(self):
 with sdpa_kernel(SDPBackend.MATH):return original_text_features(self)
DSPT.text_features=math_text_features
arms=['ce','dss_plain','dss_joint'];assert arms==global_lock['arms']
seed(SEED)
models={arm:DSPT(base,names).cuda() for arm in arms}
init=models['ce'].ctx.detach().clone()
for m in models.values():
 with torch.no_grad():m.ctx.copy_(init)
 assert [n for n,v in m.named_parameters() if v.requires_grad]==['ctx']
opts={arm:torch.optim.SGD([m.ctx],lr=.002,momentum=.9,weight_decay=.0005) for arm,m in models.items()}
schedulers={arm:torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=50) for arm,opt in opts.items()}
ref_features=features[positions[ref_ids]].cuda();ref_labels=torch.tensor(truth[ref_ids],device='cuda')
assert all(int((ref_labels==c).sum())==16 for c in range(k))
save('protocol.json',dict(dataset=a.dataset,condition='observed_noisy_labels',seed=SEED,arms=arms,method_name='DSS规则适配',full_author_method_reproduction=False,official_single_network=True,alpha=.5,prior_decay=.99,temperature=None,MDA=True,CCS=True,relabeling=False,mask_timing='end of epoch t used in epoch t+1; first masks after epoch 3',selector_update='raw current softmax before old CCS mask, every source once each epoch including warmup',batch_denominator='original full batch count; rejected examples contribute zero',all_rejected_step='zero data gradient; momentum and weight decay retained',epochs=50,warmup_epochs=3,batch_size=32,lr=.002,momentum=.9,weight_decay=.0005,cosine_T_max=50,precision='FP32 prompt; frozen visual FP16 autocast',training_loss='CE observed labels; dss_joint=.5*DSS+.5*clean-reference macro CE',reference_n=len(ref_ids),reference_sha256=reference_lock['reference_sha256'],reference_roles={'ce':'evaluation only','dss_plain':'evaluation only','dss_joint':'extra supervised loss every active step'},training_truth_used_for_weighting_or_filtering=False,extra_clean_resource_only_joint=True,group_disjoint=True,historical_clothing_evaluation_used=a.dataset=='clothing',test_used_for_selection=False,reference_file_sha256=sha(reference_path),source_sha256=input_sha256,prompt_source_sha256=sha(src),script_sha256=sha(__file__),helper_sha256=global_lock['helper_sha256'],protocol_sha256=sha(Path(__file__).with_suffix('.protocol.json')),initial_context_sha256=hashlib.sha256(init.cpu().numpy().tobytes()).hexdigest(),preflight=a.preflight,models_saved=False,large_features_saved=False,selector_probability_history_saved=False,official_track_differences=['fixed prompt-learning backbone and data split','50 epochs and three shared CE warmup epochs','fixed optimizer batch augmentation from current track','extra clean loss only in explicitly named joint adaptation']))
np.savez_compressed(O/'membership.npz',train=tr,reference=ref_ids,evaluation=ev,test=te,truth=truth,observed=noise,groups=groups.astype(str))

def reference_loss(txt):
 # Exactly 16 per class: the sample mean equals class-macro CE.
 return F.cross_entropy(ref_features@(base.logit_scale.exp()*txt.T),ref_labels)

@torch.no_grad()
def predict(arm,ids):
 if a.dataset=='clothing' and np.array_equal(ids,ev):
  original=np.array(reference_lock['original_eval_ids'],np.int64);zz=predict(arm,original)
  lookup={int(v):i for i,v in enumerate(original)}
  return zz[torch.tensor([lookup[int(v)] for v in ids])]
 assert (positions[ids]>=0).all()
 m=models[arm];m.eval();txt=m.text_features()
 z=torch.cat([(f.cuda()@(base.logit_scale.exp()*txt.T)).float().cpu() for f in features[positions[ids]].split(1024)])
 assert torch.isfinite(z).all();return z

def metrics(z,ids,baseline):
 y=truth[ids];pr=z.argmax(-1).numpy();right=pr==y;before=baseline==y
 n=np.bincount(y,minlength=k);nc=np.bincount(y,weights=right.astype(float),minlength=k);assert (n>0).all()
 ce=F.cross_entropy(z,torch.tensor(y),reduction='none').numpy()
 return dict(n=len(ids),correct=int(right.sum()),accuracy=float(right.mean()),macro=float(np.mean(nc/n)),ce=float(ce.mean()),macro_ce=float(np.mean([ce[y==c].mean() for c in range(k)])),n_per_class=n.tolist(),correct_per_class=nc.astype(int).tolist(),ce_per_class=[float(ce[y==c].mean()) for c in range(k)],recovered=int((right&~before).sum()),new_wrong=int((~right&before).sum()))

def finish_preflight(audit):
 save('preflight.json',dict(passed=True,**audit,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,script_sha256=sha(__file__),protocol_sha256=sha(Path(__file__).with_suffix('.protocol.json')),helper_sha256=global_lock['helper_sha256']))
 manifest=[dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in O.iterdir() if f.suffix in ['.npz','.json'] and f.name not in ['status.json','complete.json']]
 save('complete.json',dict(passed=True,preflight=True,seed=SEED,dataset=a.dataset,manifest=manifest));status('complete');print('PREFLIGHT COMPLETE',flush=True)

if a.preflight:
 OfficialDSS,official_loss=load_official(Path(__file__).with_name('dss_prompt_official_selector.py'),Path(__file__).with_name('dss_prompt_official_trainer.py'))
 seed(SEED*1000+4)
 x,ids=next(iter(DataLoader(Images(tr[:32],train_tf),batch_size=32,num_workers=0)))
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):visual=F.normalize(base.encode_image(x.cuda()),dim=-1).float()
 obs=torch.tensor(noise[ids.numpy()],device='cuda');ii=torch.arange(len(obs),device='cuda')
 args=SimpleNamespace(device='cuda',n_samples=len(obs),num_classes=k,n_epoch=5,alpha=.5,MDA=True,prior_decay=.99)
 official=OfficialDSS(args,obs,torch.zeros_like(obs));adapter=DSSRules(obs,k,5,.5,.99,'cuda')
 m=models['ce'];txt=m.text_features();z=visual@(base.logit_scale.exp()*txt.T)
 state_checks=[]
 for ee in range(4):
  # Actual CLIP logits plus fixed deterministic perturbations exercise trends.
  prob=(z.detach()+.03*ee*torch.arange(k,device='cuda')[None]).softmax(-1)
  official.update(ii,prob,ee);adapter.update(ii,prob,ee)
  for field in ['probs','score','current_pred','marginal_dist']:
   assert torch.equal(getattr(official,field),getattr(adapter,field)),field
  adapter.finish_epoch(ee,3)
  if ee>=2:
   c0,i0=official.select_clean_labels(ee)
   assert torch.equal(c0,adapter.clean_mask) and torch.equal(i0,adapter.ignore_mask)
  state_checks.append(dict(epoch=ee+1,state_exact=True,selected=int(adapter.clean_mask.sum()),ignored=int(adapter.ignore_mask.sum())))
 initial=[]
 for arm in arms:
  assert torch.equal(models[arm].ctx,init)
  zz=predict(arm,tr[:32]);initial.append(zz)
 assert all(torch.equal(initial[0],v) for v in initial)
 update_checks=[]
 for arm in arms:
  m=models[arm];m.train();op=opts[arm];txt=m.text_features();zz=visual@(base.logit_scale.exp()*txt.T)
  if arm=='ce':loss=F.cross_entropy(zz,obs);expected_loss=F.cross_entropy(zz,obs)
  else:
   loss,_=dss_loss(zz,obs,adapter.clean_mask,adapter.ignore_mask)
   expected_loss=official_loss(zz,obs,adapter.clean_mask,adapter.ignore_mask)
   if arm=='dss_joint':loss=.5*loss+.5*reference_loss(txt);expected_loss=.5*expected_loss+.5*reference_loss(txt)
  g=torch.autograd.grad(loss,m.ctx,retain_graph=True)[0]
  expected_g=torch.autograd.grad(expected_loss,m.ctx)[0]
  assert torch.allclose(g,expected_g,rtol=2e-4,atol=2e-5)
  before=m.ctx.detach().clone();st=copy.deepcopy(op.state_dict());op.state[m.ctx]['momentum_buffer']=torch.full_like(m.ctx,.01)
  expected_delta=-.002*(.9*op.state[m.ctx]['momentum_buffer']+g+.0005*before)
  op.zero_grad(set_to_none=True);m.ctx.grad=g.clone();op.step();err=float((m.ctx.detach()-before-expected_delta).abs().max());assert err<=2e-6
  update_checks.append(dict(arm=arm,loss_error=float(abs(loss-expected_loss)),gradient_max_error=float((g-expected_g).abs().max()),sgd_equation_error=err,original_batch_n=len(obs),selected=int(adapter.clean_mask.sum()),reference_used=arm=='dss_joint'))
  with torch.no_grad():m.ctx.copy_(before)
  op.load_state_dict(st);op.zero_grad(set_to_none=True)
 m=models['dss_plain'];txt=m.text_features();zz=visual@(base.logit_scale.exp()*txt.T);zero,_=dss_loss(zz,obs,torch.zeros_like(adapter.clean_mask),adapter.ignore_mask)
 zg=torch.autograd.grad(zero,m.ctx)[0];assert float(zero)==0 and torch.equal(zg,torch.zeros_like(zg))
 before=m.ctx.detach().clone();op=opts['dss_plain'];st=copy.deepcopy(op.state_dict());op.state[m.ctx]['momentum_buffer']=torch.full_like(m.ctx,.01);m.ctx.grad=zg
 expected_delta=-.002*(.9*op.state[m.ctx]['momentum_buffer']+.0005*before);op.step()
 zero_error=float((m.ctx.detach()-before-expected_delta).abs().max());assert zero_error<=2e-6 and not torch.equal(m.ctx,before)
 with torch.no_grad():m.ctx.copy_(before)
 op.load_state_dict(st);op.zero_grad(set_to_none=True)
 replay=[]
 if a.dataset=='clothing':
  old=R/'results'/f'ce_cleanref_sustained_clothing_s{SEED}_20261030';manifest={v['name']:v['sha256'] for v in json.loads((old/'complete.json').read_text())['manifest']}
  name='prediction_ce_train_e00.npz';oldpath=old/name;assert sha(oldpath)==manifest[name]
  previous=dict(np.load(oldpath));lookup={int(v):i for i,v in enumerate(previous['ids'])};jj=np.array([lookup[int(v)] for v in tr[:32]])
  zz=initial[0];y=torch.tensor(truth[tr[:32]]);ce=F.cross_entropy(zz,y,reduction='none').numpy();other=zz.clone();other[torch.arange(len(zz)),y]=-float('inf');margin=(zz[torch.arange(len(zz)),y]-other.max(-1).values).numpy()
  mismatches=int(np.sum(zz.argmax(-1).numpy()!=previous['prediction'][jj]));assert mismatches==0
  assert np.allclose(ce,previous['ce'][jj],rtol=2e-4,atol=2e-5) and np.allclose(margin,previous['margin'][jj],rtol=2e-4,atol=2e-5)
  replay.append(dict(prediction_mismatches=mismatches,ce_max_error=float(np.max(np.abs(ce-previous['ce'][jj]))),margin_max_error=float(np.max(np.abs(margin-previous['margin'][jj])))))
 # Measure full-training selector storage as well as the one-batch arithmetic.
 # Three histories cover two live arms plus transient cloning at the e3 fork.
 history_reserve=[torch.zeros(len(tr),50,k,device='cuda') for _ in range(3)]
 torch.cuda.synchronize();history_reserve_mib=sum(t.numel()*t.element_size() for t in history_reserve)/2**20
 finish_preflight(dict(official_state_checks=state_checks,update_checks=update_checks,all_none_gradient_zero=True,all_none_sgd_error=zero_error,initial_clone_exact=True,initial_clothing_replay=replay,loss_denominator='original batch',joint_reference_labels='permitted clean R labels',selector_truth_input=False,full_history_reserve_mib=history_reserve_mib,full_history_reserve_count=3))
 sys.exit(0)

# Only observed noisy targets are accepted by the selector. Truth is used below
# exclusively for evaluation/diagnostic reports, never to update either mask.
source_pos=np.full(len(truth),-1,np.int64);source_pos[tr]=np.arange(len(tr))
selectors={'dss_plain':DSSRules(torch.tensor(noise[tr]),k,50,.5,.99,'cuda')}
counts={arm:0 for arm in arms};history=[];steps=[];replay=[];selector_history=[]
exposure={arm:np.zeros(len(tr),np.int32) for arm in arms};weight_sums={arm:np.zeros(len(tr),np.float64) for arm in arms}
class_mass={arm:np.zeros(k,np.float64) for arm in arms};ignored_sums={arm:np.zeros(len(tr),np.int32) for arm in arms}
old_run=R/'results'/f'ce_cleanref_sustained_clothing_s{SEED}_20261030'
old_manifest={v['name']:v['sha256'] for v in json.loads((old_run/'complete.json').read_text())['manifest']} if a.dataset=='clothing' else {}
columns=['epoch','batch','arm','n','loss','dss_ce','reference_ce','mass','mass_sq','selected','ignored_logits','grad_norm','step_norm','momentum_norm','seconds','lr']
for epoch in range(51):
 if epoch:
  seed(SEED*1000+epoch)
  loader=DataLoader(Images(tr,train_tf),batch_size=32,shuffle=True,num_workers=2,pin_memory=True,generator=torch.Generator().manual_seed(SEED*1000+epoch))
  seen=[];active=['ce'] if epoch<=3 else arms
  status('training',epoch=epoch,batch=0,total_batches=len(loader),total_epochs=50,counts=counts)
  for bi,(x,ids) in enumerate(loader):
   idx=ids.numpy();pos=source_pos[idx];assert (pos>=0).all();seen.extend(idx.tolist());obs=torch.tensor(noise[idx],device='cuda');ii=torch.tensor(pos,device='cuda')
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):visual=F.normalize(base.encode_image(x.cuda()),dim=-1).float()
   for arm in active:
    tick=time.time();m=models[arm];m.train();opt=opts[arm];opt.zero_grad(set_to_none=True);txt=m.text_features();z=visual@(base.logit_scale.exp()*txt.T)
    rr=None;ignored=0
    if arm=='ce':
     loss=F.cross_entropy(z,obs);dloss=loss;w=torch.ones(len(idx),device='cuda');ignore=torch.zeros_like(z,dtype=torch.bool)
     if epoch<=3:selectors['dss_plain'].update(ii,z.detach().softmax(-1),epoch-1)
    else:
     selector=selectors[arm];clean=selector.clean_mask[ii].clone();ignore=selector.ignore_mask[ii].clone()
     # Official order: update current selector state from RAW logits, then apply
     # the PREVIOUS epoch's masks to this batch loss. Targets never change.
     selector.update(ii,z.detach().softmax(-1),epoch-1)
     dloss,_=dss_loss(z,obs,clean,ignore);w=clean.float();loss=dloss;ignored=int(ignore.sum())
     if arm=='dss_joint':rr=reference_loss(txt);loss=.5*dloss+.5*rr
    loss.backward();assert torch.isfinite(m.ctx.grad).all();gn=float(m.ctx.grad.norm());before=m.ctx.detach().clone();opt.step();assert torch.isfinite(m.ctx).all()
    stepnorm=float((m.ctx.detach()-before).norm());momentum=float(opt.state[m.ctx]['momentum_buffer'].norm());wn=w.cpu().numpy()
    exposure[arm][pos]+=1;weight_sums[arm][pos]+=wn;ignored_sums[arm][pos]+=ignore.sum(1).cpu().numpy().astype(np.int32);class_mass[arm]+=np.bincount(noise[idx],weights=wn,minlength=k)
    counts[arm]+=1;steps.append([epoch,bi,arms.index(arm),len(idx),float(loss.detach()),float(dloss.detach()),float(rr.detach()) if rr is not None else float('nan'),float(w.sum()),float(w.square().sum()),int(w.sum()),ignored,gn,stepnorm,momentum,time.time()-tick,opt.param_groups[0]['lr']])
    if epoch in [4,10,25,46,50] and bi==0:
     save(f'first_masks_{arm}_e{epoch:02d}.json',dict(ids=idx.tolist(),observed=noise[idx].tolist(),clean_mask=wn.astype(bool).tolist(),ignore_mask=ignore.cpu().tolist(),masks_from_epoch=epoch-1 if arm!='ce' else None,original_batch_n=len(idx),loss=float(loss.detach()),dss_loss=float(dloss.detach()),reference_loss=float(rr.detach()) if rr is not None else None,selector_update_before_loss=True,labels_unchanged=True))
   if bi%50==0:status('training',epoch=epoch,batch=bi+1,total_batches=len(loader),total_epochs=50,counts=counts,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
  assert np.array_equal(np.sort(seen),np.sort(tr))
  for arm in active:schedulers[arm].step()
  if epoch<=3:selectors['dss_plain'].finish_epoch(epoch-1,3)
  else:
   for selector in selectors.values():selector.finish_epoch(epoch-1,3)
 if epoch==3:
  m0=models['ce'];o0=opts['ce'];s0=schedulers['ce'];audit=[]
  for arm in arms[1:]:
   with torch.no_grad():models[arm].ctx.copy_(m0.ctx)
   opts[arm].load_state_dict(copy.deepcopy(o0.state_dict()));schedulers[arm].load_state_dict(copy.deepcopy(s0.state_dict()));counts[arm]=counts['ce'];exposure[arm]=exposure['ce'].copy();weight_sums[arm]=weight_sums['ce'].copy();class_mass[arm]=class_mass['ce'].copy()
   assert torch.equal(models[arm].ctx,m0.ctx) and torch.equal(opts[arm].state[models[arm].ctx]['momentum_buffer'],o0.state[m0.ctx]['momentum_buffer'])
   assert schedulers[arm].state_dict()==s0.state_dict();audit.append(dict(arm=arm,ctx_equal=True,momentum_equal=True,scheduler_equal=True))
  selectors['dss_joint']=DSSRules(torch.tensor(noise[tr]),k,50,.5,.99,'cuda');selectors['dss_joint'].clone_from(selectors['dss_plain'])
  for field in ['probs','score','current_pred','marginal_dist','clean_mask','ignore_mask','update_count']:assert torch.equal(getattr(selectors['dss_joint'],field),getattr(selectors['dss_plain'],field))
  save('branch_e03_audit.json',dict(passed=True,branches=audit,shared_warmup_updates=counts['ce'],selector_state_exact=True,selector_history_epochs=3))
 if epoch>=3:
  selector_row=dict(epoch=epoch,arms={})
  payload={'ids':tr,'arms':np.array(arms[1:])}
  for arm,selector in selectors.items():
   clean=selector.clean_mask.cpu().numpy();ignore=selector.ignore_mask.cpu().numpy();prior=selector.marginal_dist.cpu().numpy()
   assert np.all(selector.update_count.cpu().numpy()==epoch)
   payload[arm+'_clean']=np.packbits(clean);payload[arm+'_ignored_count']=ignore.sum(1).astype(np.uint16);payload[arm+'_prior']=prior
   # Truth enters this reporting-only diagnostic after masks are finalized.
   correct=noise[tr]==truth[tr]
   selector_row['arms'][arm]=dict(selected=int(clean.sum()),selected_fraction=float(clean.mean()),ignored_logits=int(ignore.sum()),ignored_target_logits=int(ignore[np.arange(len(tr)),noise[tr]].sum()),prior=prior.tolist(),observed_class_selected=np.bincount(noise[tr],weights=clean,minlength=k).astype(int).tolist(),selected_clean_label_count=int((clean&correct).sum()),selected_noisy_label_count=int((clean&~correct).sum()),truth_role='post-selection diagnosis only',probability_history_in_memory=True)
   assert selector_row['arms'][arm]['ignored_target_logits']==0
  np.savez_compressed(O/f'selector_mask_e{epoch:02d}.npz',**payload);selector_history.append(selector_row);save('selector_history.json',selector_history)
 status('evaluation',epoch=epoch,total_epochs=50,counts=counts)
 row=dict(epoch=epoch,elapsed=time.time()-start,arms={});splits={'reference':ref_ids,'evaluation':ev}
 if epoch in [0,3,10,25] or epoch>=46:splits['train']=tr
 if epoch>=46:splits['test']=te
 actual_arms=['ce'] if epoch<3 else arms
 for split,splitids in splits.items():
  baseline=None
  for arm in actual_arms:
   z=predict(arm,splitids);pr=z.argmax(-1).numpy()
   if arm=='ce':baseline=pr
   row['arms'].setdefault(arm,{})[split]=metrics(z,splitids,baseline)
   if epoch in [0,3,10,25] or epoch>=46:
    y=torch.tensor(truth[splitids]);ce=F.cross_entropy(z,y,reduction='none').numpy();other=z.clone();other[torch.arange(len(z)),y]=-float('inf');margin=(z[torch.arange(len(z)),y]-other.max(-1).values).numpy()
    name=f'prediction_{arm}_{split}_e{epoch:02d}.npz';np.savez_compressed(O/name,ids=splitids,prediction=pr.astype(np.int16),ce=ce,margin=margin)
    if a.dataset=='clothing' and arm=='ce' and split!='reference':
     oldpath=old_run/name;assert sha(oldpath)==old_manifest[name];previous=dict(np.load(oldpath));lookup={int(v):i for i,v in enumerate(previous['ids'])};jj=np.array([lookup[int(v)] for v in splitids])
     check=dict(arm=arm,epoch=epoch,split=split,n=len(splitids),prediction_mismatches=int(np.sum(pr!=previous['prediction'][jj])),ce_max_error=float(np.max(np.abs(ce-previous['ce'][jj]))),margin_max_error=float(np.max(np.abs(margin-previous['margin'][jj]))))
     assert check['prediction_mismatches']==0 and np.allclose(ce,previous['ce'][jj],rtol=2e-4,atol=2e-5) and np.allclose(margin,previous['margin'][jj],rtol=2e-4,atol=2e-5),check
     replay.append(check);save('replay_audit.json',dict(checks=replay,passed=True))
 if epoch<3:
  for arm in arms[1:]:row['arms'][arm]=copy.deepcopy(row['arms']['ce'])
 if epoch==3:
  assert all(row['arms'][arm]==row['arms']['ce'] for arm in arms[1:])
 history.append(row);save('history.json',history)
 if epoch in [3,10,25,40,50]:
  np.savez_compressed(O/f'step_audit_e{epoch:02d}.npz',rows=np.array(steps,np.float64),columns=np.array(columns))
  np.savez_compressed(O/f'weight_audit_e{epoch:02d}.npz',ids=tr,arms=np.array(arms),exposures=np.stack([exposure[arm] for arm in arms]),weight_sums=np.stack([weight_sums[arm] for arm in arms]),class_mass=np.stack([class_mass[arm] for arm in arms]),ignored_sums=np.stack([ignored_sums[arm] for arm in arms]))
 print('EPOCH',epoch,'elapsed',round(time.time()-start),'eval',[(arm,round(row['arms'][arm]['evaluation']['accuracy'],5)) for arm in arms],flush=True)
expected=50*((len(tr)+31)//32)
assert all(n==expected for n in counts.values()) and all(np.all(exposure[arm]==50) for arm in arms)
assert len(replay)==23 if a.dataset=='clothing' else len(replay)==0
save('result.json',dict(passed=True,dataset=a.dataset,seed=SEED,method_name='DSS规则适配',full_author_method_reproduction=False,updates=counts,expected_updates=expected,reference_n=len(ref_ids),reference_sha256=reference_lock['reference_sha256'],elapsed=time.time()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,models_saved=False,large_features_saved=False,selector_probability_history_saved=False,last5={arm:{split:{key:float(np.mean([h['arms'][arm][split][key] for h in history[-5:]])) for key in ['accuracy','macro','ce','macro_ce','correct','recovered','new_wrong']} for split in ['evaluation','test','reference']} for arm in arms}))
manifest=[dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in O.iterdir() if f.suffix in ['.npz','.json'] and f.name not in ['status.json','complete.json']]
save('complete.json',dict(passed=True,seed=SEED,dataset=a.dataset,manifest=manifest,elapsed=time.time()-start));status('complete');print('COMPLETE',flush=True)
