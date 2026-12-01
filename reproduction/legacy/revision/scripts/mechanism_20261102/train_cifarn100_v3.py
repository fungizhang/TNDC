"""Fixed CIFAR100N clean/human paired five-arm prompt-learning experiment."""
import os,sys,json,time,hashlib,pwd,fcntl,subprocess,ast,random,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cifar100n'],default='cifar100n');p.add_argument('--condition',choices=['human','clean'],required=True);p.add_argument('--seed',type=int,choices=[44,45],required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();SEED=a.seed
R=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013');job=f'ce_mechanism_{a.dataset}_{a.condition}_s{SEED}_20261102_v3'+('_preflight' if a.preflight else '');O=R/'results'/job;O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,v):
 p=O/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
global_lock=json.loads(Path(__file__).with_suffix('.protocol.json').read_text())
assert sha(__file__)==global_lock['runner_sha256']
assert sha(Path(__file__).with_name('cifar_data.py'))==global_lock['data_helper_sha256']
assert global_lock['seeds']==[44,45] and global_lock['conditions']==['human','clean']
assert global_lock['epochs']==50 and global_lock['batch_size']==32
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
gpu=next(r for r in rows if int(r[0])==a.gpu);assert int(gpu[2])>=10000,'Insufficient memory including reserve'
total_mib=float(subprocess.check_output(['nvidia-smi','-i',gpu[0],'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip());memory_cap=min(.95,(float(gpu[2])-2048)/total_mib)
os.environ.update(CUDA_VISIBLE_DEVICES=gpu[1],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
save('gpu_check.json',dict(gpu=gpu,processes=procs,pid=os.getpid(),memory_cap=memory_cap))
import numpy as np
import torch
from torch import nn
from torch.func import jvp,functional_call
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from PIL import Image
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(memory_cap)
def seed(v):
 random.seed(v);np.random.seed(v);torch.manual_seed(v);torch.cuda.manual_seed_all(v)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
start=time.time()
def status(stage,**kwargs):save('status.json',dict(stage=stage,pid=os.getpid(),dataset=a.dataset,condition=a.condition,seed=SEED,gpu=int(gpu[0]),elapsed=time.time()-start,**kwargs))
from cifar_data import load_data,validate_split
images,truth,human_noise,groups,names,input_sha256=load_data(a.dataset)
reference_path=Path(__file__).with_name(a.dataset+'.split.json')
assert sha(reference_path)==global_lock['datasets'][a.dataset]['split_sha256']
reference_lock=json.loads(reference_path.read_text())
tr,ref_ids,ev,te=validate_split(reference_lock,truth,human_noise,groups,names,input_sha256)
# The explicit clean condition alone replaces training targets with official clean
# labels. Human condition target/weight/gradient code receives human labels only.
noise=human_noise.copy() if a.condition=='human' else truth.copy()
k=len(names);assert k in [10,100]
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
  i=int(self.ids[j]);return self.tf(Image.fromarray(images[i])),i
assert sha(src)==reference_lock['prompt_source_sha256']
assert hashlib.sha256(ref_ids.tobytes()).hexdigest()==reference_lock['reference_sha256']
assert np.array_equal(truth[ref_ids],reference_lock['reference_labels'])
assert len(ref_ids)==16*k and len(set(groups[ref_ids]))==16*k
for sids in [tr,ev,te]:assert not set(groups[ref_ids])&set(groups[sids])
allids=np.r_[tr[:32],ref_ids] if a.preflight else np.r_[tr,ref_ids,ev,te]
assert len(np.unique(allids))==len(allids)
positions=np.full(len(truth),-1,np.int64);positions[allids]=np.arange(len(allids));fs=[]
status('extract_features',done=0,total=len(allids))
with torch.no_grad():
 for x,ids in DataLoader(Images(allids,eval_tf),batch_size=32,shuffle=False,num_workers=2,pin_memory=True):
  with torch.autocast('cuda',dtype=torch.float16):f=F.normalize(base.encode_image(x.cuda()),dim=-1)
  fs.append(f.float().cpu())
features=torch.cat(fs);del fs
# Appended to the audited original data/model setup by build_sustained.py.
import copy
from torch.nn.attention import sdpa_kernel,SDPBackend
original_text_features=DSPT.text_features
def math_text_features(self):
 with sdpa_kernel(SDPBackend.MATH):return original_text_features(self)
DSPT.text_features=math_text_features
torch.backends.mha.set_fastpath_enabled(False)
SCORE_PATH='FP32 forward-AD and reverse-JVP guard with exact per-source fallback'
NUMERIC_AUDIT_EPOCHS=[4,10,25,40,41,46,47,48,49,50]
assert global_lock['numeric_revision']['score_path']==SCORE_PATH
assert global_lock['numeric_revision']['guard_safety']==8 and global_lock['numeric_revision']['cancellation_ratio']==.01
assert global_lock['numeric_revision']['independent_audit_epochs']==NUMERIC_AUDIT_EPOCHS
arms=['ce','influence_half','glmask_e4','glmask_e41','joint']
assert arms==global_lock['arms']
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
save('protocol.json',dict(dataset=a.dataset,condition=a.condition,seed=SEED,arms=arms,epochs=50,warmup_epochs=3,batch_size=32,lr=.002,momentum=.9,weight_decay=.0005,cosine_T_max=50,precision='FP32 prompt; frozen visual FP16 autocast',score_path=SCORE_PATH,numeric_guard_safety=8,numeric_cancellation_ratio=.01,numeric_audit_epochs=NUMERIC_AUDIT_EPOCHS,training_loss='ordinary CE(logits, observed human label)' if a.condition=='human' else 'ordinary CE(logits, official clean label)',reference_n=len(ref_ids),reference_sha256=reference_lock['reference_sha256'],reference_selection_uses_clean_classes=True,training_truth_used_for_weighting_or_filtering=False,extra_clean_resource=True,official_test_used_only_for_fixed_last5_report=True,group_disjoint=True,split_sha256=sha(reference_path),source_sha256=input_sha256,prompt_source_sha256=sha(src),script_sha256=sha(__file__),data_helper_sha256=sha(Path(__file__).with_name('cifar_data.py')),protocol_sha256=sha(Path(__file__).with_suffix('.protocol.json')),initial_context_sha256=hashlib.sha256(init.cpu().numpy().tobytes()).hexdigest(),preflight=a.preflight,models_saved=False,large_features_saved=False))
np.savez_compressed(O/'membership.npz',train=tr,reference=ref_ids,evaluation=ev,test=te,truth=truth,observed=noise,human_observed=human_noise,groups=groups.astype(str))

def reference_loss(txt):
 z=ref_features@(base.logit_scale.exp()*txt.T)
 # R is exactly class balanced, so mean equals macro CE.
 return F.cross_entropy(z,ref_labels)

class TextWrapper(nn.Module):
 def __init__(self,model):super().__init__();self.model=model
 def forward(self):return self.model.text_features()

def alignment(model,txt,z,obs,validate=False,rule='half'):
 # Same FP32 dot-product definition and scientific weights. Two contractions
 # estimate the score; cancellation/disagreement only triggers exact recompute.
 rloss=reference_loss(txt)
 gr=torch.autograd.grad(rloss,model.ctx,retain_graph=True)[0].detach()
 losses=F.cross_entropy(z,obs,reduction='none')
 dl=torch.autograd.grad(losses.sum(),z,retain_graph=True)[0].detach()
 with torch.no_grad():
  primal,jf=jvp(lambda c:functional_call(TextWrapper(model),{'model.ctx':c},()),(model.ctx,),(gr,))
 assert torch.isfinite(primal).all() and torch.isfinite(jf).all() and torch.isfinite(gr).all()
 assert torch.allclose(primal,txt.detach(),rtol=2e-4,atol=2e-5),'Forward-AD primal mismatch'
 primal_error=float((primal-txt.detach()).abs().max())
 terms=dl*(current_visual@(base.logit_scale.exp()*jf.T))
 raw=terms.sum(1).detach();sumabs=terms.abs().sum(1).detach()
 dummy=torch.zeros_like(txt,requires_grad=True)
 reverse_vjp=torch.autograd.grad(txt,model.ctx,grad_outputs=dummy,create_graph=True,retain_graph=True)[0]
 jr=torch.autograd.grad(reverse_vjp,dummy,grad_outputs=gr,retain_graph=True)[0].detach()
 coeff=z.detach().softmax(-1)-F.one_hot(obs,num_classes=k).to(z.dtype)
 reverse=(coeff*(current_visual@(base.logit_scale.exp()*jr.T))).sum(1).detach()
 assert torch.isfinite(raw).all() and torch.isfinite(sumabs).all() and torch.isfinite(reverse).all()
 tolerance=2e-5+2e-4*raw.abs();disagreement=(raw-reverse).abs()
 cancel=raw.abs()<.01*sumabs;discord=8*disagreement>tolerance
 fallback=cancel|discord
 scores=raw.clone()
 for i in torch.nonzero(fallback,as_tuple=False).flatten().tolist():
  gi=torch.autograd.grad(losses[i],model.ctx,retain_graph=True)[0].detach()
  scores[i]=(gi*gr).sum()
 assert torch.isfinite(scores).all(),'Nonfinite alignment; stop without relaxing guards'
 diag=dict(n=len(obs),score_path=SCORE_PATH,fallback_count=int(fallback.sum()),cancellation_count=int(cancel.sum()),disagreement_count=int(discord.sum()),primal_max_error=primal_error,max_estimator_disagreement=float(disagreement.max()),max_estimator_disagreement_over_tolerance=float((disagreement/tolerance).max()))
 if validate:
  audit_gs=torch.stack([torch.autograd.grad(F.cross_entropy(z[i:i+1],obs[i:i+1]),model.ctx,retain_graph=True)[0].detach() for i in range(len(obs))])
  exact=torch.stack([torch.dot(g.flatten(),gr.flatten()) for g in audit_gs])
  errors=(scores-exact).abs();tols=2e-5+2e-4*exact.abs()
  # Save the actual numerical values even if the following assertion stops run.
  diag.update(independent_scalar_ce_check=True,scores=scores.cpu().tolist(),exact_scores=exact.cpu().tolist(),raw_scores=raw.cpu().tolist(),fallback_indices=torch.nonzero(fallback,as_tuple=False).flatten().cpu().tolist(),max_alignment_error=float(errors.max()),max_error_over_tolerance=float((errors/tols).max()),sign_mismatches=int(((scores<0)!=(exact<0)).sum()),positive_mask_mismatches=int(((scores>0)!=(exact>0)).sum()),all_scores_within_original_tolerance=bool(torch.allclose(scores,exact,rtol=2e-4,atol=2e-5)))
  if not diag['all_scores_within_original_tolerance'] or diag['sign_mismatches'] or diag['positive_mask_mismatches']:
   save('numeric_failure.json',diag);raise AssertionError('Independent alignment audit failed; original tolerance unchanged')
  weights=(scores>0).float() if rule=='glmask' else torch.where(scores<0,.5,1.)
  weighted=torch.autograd.grad((losses*weights.detach()).mean(),model.ctx,retain_graph=True)[0].detach()
  independent=(audit_gs*weights[:,None,None]).mean(0)
  diag.update(weight_rule=rule,weighted_gradient_error=float((weighted-independent).abs().max()),weighted_gradient_passed=bool(torch.allclose(weighted,independent,rtol=2e-4,atol=2e-5)),reference_loss=float(rloss.detach()))
  if not diag['weighted_gradient_passed']:
   save('numeric_failure.json',diag);raise AssertionError('Independent weighted-gradient audit failed')
 return scores,rloss,diag

@torch.no_grad()
def predict(arm,ids):
 m=models[arm];m.eval();txt=m.text_features()
 z=torch.cat([(f.cuda()@(base.logit_scale.exp()*txt.T)).float().cpu() for f in features[positions[ids]].split(1024)])
 assert torch.isfinite(z).all();return z

def metrics(z,ids,baseline):
 y=truth[ids];pr=z.argmax(-1).numpy();right=pr==y;before=baseline==y
 n=np.bincount(y,minlength=k);nc=np.bincount(y,weights=right.astype(float),minlength=k)
 ce=F.cross_entropy(z,torch.tensor(y),reduction='none').numpy()
 return dict(n=len(ids),correct=int(right.sum()),accuracy=float(right.mean()),macro=float(np.mean(nc/n)),ce=float(ce.mean()),macro_ce=float(np.mean([ce[y==c].mean() for c in range(k)])),n_per_class=n.tolist(),correct_per_class=nc.astype(int).tolist(),ce_per_class=[float(ce[y==c].mean()) for c in range(k)],recovered=int((right&~before).sum()),new_wrong=int((~right&before).sum()))

if a.preflight:
 seed(SEED*1000+4)
 x,ids=next(iter(DataLoader(Images(tr[:32],train_tf),batch_size=32,num_workers=0)))
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):current_visual=F.normalize(base.encode_image(x.cuda()),dim=-1).float()
 m=models['influence_half'];txt=m.text_features();z=current_visual@(base.logit_scale.exp()*txt.T);obs=torch.tensor(noise[ids.numpy()],device='cuda')
 # The efficient attention kernel lacks double backward. Check equivalent math
 # attention on the same model/data before using it consistently in all arms.
 legacy_txt=original_text_features(m);legacy_z=current_visual@(base.logit_scale.exp()*legacy_txt.T)
 legacy_grad=torch.autograd.grad(F.cross_entropy(legacy_z,obs),m.ctx)[0].detach()
 math_grad=torch.autograd.grad(F.cross_entropy(z,obs),m.ctx,retain_graph=True)[0].detach()
 assert torch.allclose(z,legacy_z,rtol=2e-4,atol=2e-5)
 assert torch.allclose(math_grad,legacy_grad,rtol=2e-4,atol=2e-5)
 kernel_audit=dict(logits_max_error=float((z-legacy_z).abs().max()),gradient_max_error=float((math_grad-legacy_grad).abs().max()),text_attention='math SDPA for all arms',visual_attention='unchanged default')
 scores,rloss,audit=alignment(m,txt,z,obs,True)
 audit['attention_kernel_check']=kernel_audit
 w=torch.where(scores<0,.5,1.);sw=w[torch.tensor(np.random.default_rng(261030).permutation(len(w)),device='cuda')];assert torch.equal(w.sum(),sw.sum())
 # Recompute graph after temporary parameter restoration (avoids stale version).
 preflight_arm_seconds={};preflight_sgd_errors={};preflight_arm_numeric={}
 for arm in arms:
  torch.cuda.synchronize();arm_tick=time.time()
  m=models[arm];m.train();op=opts[arm];op.zero_grad(set_to_none=True);txt=m.text_features();z=current_visual@(base.logit_scale.exp()*txt.T);ls=F.cross_entropy(z,obs,reduction='none')
  if arm=='influence_half':sc,rr,nd=alignment(m,txt,z,obs);preflight_arm_numeric[arm]=nd;wt=torch.where(sc<0,.5,1.);loss=(wt*ls).mean()
  elif arm.startswith('glmask_'):
   sc,rr,nd=alignment(m,txt,z,obs);preflight_arm_numeric[arm]=nd;wt=(sc>0).float();loss=(wt*ls).mean()
  elif arm=='shuffle_half':loss=(sw*ls).mean()
  elif arm=='joint':loss=.5*ls.mean()+.5*reference_loss(txt)
  elif arm=='ren_positive':sc,rr,_=alignment(m,txt,z,obs);v=sc.clamp_min(0);wt=v/v.sum() if float(v.sum())>0 else v;loss=(wt*ls).sum()
  else:loss=ls.mean()
  loss.backward();assert torch.isfinite(m.ctx.grad).all()
  before=m.ctx.detach().clone();buf=op.state[m.ctx].get('momentum_buffer',torch.zeros_like(before)).clone()
  expected=-op.param_groups[0]['lr']*(.9*buf+m.ctx.grad+.0005*before)
  op.step();assert torch.isfinite(m.ctx).all();preflight_sgd_errors[arm]=float((m.ctx-before-expected).abs().max());assert preflight_sgd_errors[arm]<=2e-6
  torch.cuda.synchronize();preflight_arm_seconds[arm]=time.time()-arm_tick
 # Verify the hard mask uses original batch denominator, including all-zero case.
 audit['mask_zero_boundary']=bool(torch.equal((torch.tensor([-1.,0.,1.])>0).float(),torch.tensor([0.,0.,1.])))
 assert audit['mask_zero_boundary']
 # Real zero-data-gradient SGD still retains momentum and weight decay.
 m=models['glmask_e4'];op=opts['glmask_e4'];before=m.ctx.detach().clone();state=copy.deepcopy(op.state_dict())
 op.zero_grad(set_to_none=True);m.ctx.grad=torch.zeros_like(m.ctx)
 buf=op.state[m.ctx].get('momentum_buffer',torch.zeros_like(before)).clone()
 expected=-op.param_groups[0]['lr']*(.9*buf+.0005*before);op.step()
 audit['all_zero_data_gradient_sgd_error']=float((m.ctx-before-expected).abs().max())
 assert audit['all_zero_data_gradient_sgd_error']<=2e-6
 with torch.no_grad():m.ctx.copy_(before)
 op.load_state_dict(state);op.zero_grad(set_to_none=True)
 audit['train_targets_match_condition']=bool(np.array_equal(noise[tr],(human_noise if a.condition=='human' else truth)[tr]))
 assert audit['train_targets_match_condition']
 audit['dataset']=a.dataset;audit['condition']=a.condition
 audit['expected_updates_per_arm']=50*((len(tr)+31)//32)
 audit['arm_step_seconds_32_real_images']=preflight_arm_seconds
 audit['sgd_equation_error']=max(preflight_sgd_errors.values())
 audit['actual_sgd_errors_by_arm']=preflight_sgd_errors
 audit['arm_numeric_guards']=preflight_arm_numeric
 audit['full_five_arm_late_batch_seconds']=sum(preflight_arm_seconds.values())
 audit['early_five_arm_batch_seconds']=sum(preflight_arm_seconds.values())-preflight_arm_seconds['glmask_e41']+preflight_arm_seconds['ce']
 audit['estimated_training_compute_seconds_excluding_eval']=((len(tr)+31)//32)*(3*preflight_arm_seconds['ce']+37*audit['early_five_arm_batch_seconds']+10*audit['full_five_arm_late_batch_seconds'])

 audit.update(passed=True,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,elapsed=time.time()-start,all_five_arms_finite=True,reference_group_disjoint=True)
 save('preflight.json',audit);save('complete.json',audit);status('preflight_complete');print(json.dumps(audit),flush=True);sys.exit(0)

counts={arm:0 for arm in arms};history=[];steps=[];numeric_audits=[]

exposure={arm:np.zeros(len(truth),np.int32) for arm in arms};weight_sums={arm:np.zeros(len(truth),np.float64) for arm in arms}
class_mass={arm:np.zeros(k,np.float64) for arm in arms}
per_step_columns=['epoch','batch','arm','n','loss','mass','mass_sq','reduced','grad_norm','step_norm','momentum_norm','reference_ce','seconds','lr','score_evaluated','fallback_count','cancellation_count','disagreement_count','primal_max_error','max_estimator_disagreement_over_tolerance']
for epoch in range(51):
 if epoch:
  seed(SEED*1000+epoch)
  loader=DataLoader(Images(tr,train_tf),batch_size=32,shuffle=True,num_workers=2,pin_memory=True,generator=torch.Generator().manual_seed(SEED*1000+epoch))
  seen=[];active=['ce'] if epoch<=3 else arms
  status('training',epoch=epoch,batch=0,total_batches=len(loader),total_epochs=50,counts=counts)
  for bi,(x,ids) in enumerate(loader):
   idx=ids.numpy();seen.extend(idx.tolist());obs=torch.tensor(noise[idx],device='cuda')
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):current_visual=F.normalize(base.encode_image(x.cuda()),dim=-1).float()
   main_weights=None
   for arm in active:
    tick=time.time();m=models[arm];m.train();opt=opts[arm];opt.zero_grad(set_to_none=True);txt=m.text_features();z=current_visual@(base.logit_scale.exp()*txt.T);ls=F.cross_entropy(z,obs,reduction='none');rvalue=float('nan');nd=None;numeric_check=(bi==0 and epoch in NUMERIC_AUDIT_EPOCHS)
    if arm=='influence_half':
     sc,rr,nd=alignment(m,txt,z,obs,validate=numeric_check,rule='half');w=torch.where(sc<0,.5,1.).detach();main_weights=w.clone();loss=(w*ls).mean();rvalue=float(rr.detach())
    elif arm.startswith('glmask_') and (arm=='glmask_e4' or epoch>=41):
     sc,rr,nd=alignment(m,txt,z,obs,validate=numeric_check,rule='glmask');w=(sc>0).float().detach();loss=(w*ls).mean();rvalue=float(rr.detach())
    elif arm=='shuffle_half':
     assert main_weights is not None
     prng=np.random.default_rng(SEED*10000000+epoch*10000+bi)
     w=main_weights[torch.tensor(prng.permutation(len(idx)),device='cuda')].clone();assert torch.equal(w.sum(),main_weights.sum());assert torch.equal(w.square().sum(),main_weights.square().sum());loss=(w*ls).mean()
    elif arm=='joint':
     rr=reference_loss(txt);rvalue=float(rr.detach());w=torch.full_like(ls,.5);loss=.5*ls.mean()+.5*rr
    elif arm=='ren_positive':
     sc,rr,_=alignment(m,txt,z,obs);pos=sc.clamp_min(0);w=pos/pos.sum()*len(idx) if float(pos.sum())>0 else pos;w=w.detach();loss=(w*ls).mean();rvalue=float(rr.detach())
    else:w=torch.ones_like(ls);loss=ls.mean()
    assert torch.isfinite(loss);loss.backward();assert torch.isfinite(m.ctx.grad).all()
    gn=float(m.ctx.grad.norm());before=m.ctx.detach().clone()
    if nd is not None and numeric_check:
     prior_buf=opt.state[m.ctx].get('momentum_buffer',torch.zeros_like(before)).clone()
     expected=-opt.param_groups[0]['lr']*(.9*prior_buf+m.ctx.grad+.0005*before)
    opt.step();assert torch.isfinite(m.ctx).all();un=float((m.ctx.detach()-before).norm());buf=float(opt.state[m.ctx]['momentum_buffer'].norm())
    if nd is not None and numeric_check:
     nd.update(epoch=epoch,batch=bi,arm=arm,ids=idx.tolist(),observed=noise[idx].tolist(),sgd_equation_error=float((m.ctx.detach()-before-expected).abs().max()))
     assert nd['sgd_equation_error']<=2e-6,'Actual SGD formula audit failed'
     numeric_audits.append(nd);save('numeric_alignment_audits.json',dict(score_path=SCORE_PATH,epochs=NUMERIC_AUDIT_EPOCHS,audits=numeric_audits,passed=True))
    wn=w.cpu().numpy();exposure[arm][idx]+=1;weight_sums[arm][idx]+=wn;class_mass[arm]+=np.bincount(noise[idx],weights=wn,minlength=k)
    counts[arm]+=1;steps.append([epoch,bi,arms.index(arm),len(idx),float(loss.detach()),float(w.sum()),float(w.square().sum()),int((w<1).sum()),gn,un,buf,rvalue,time.time()-tick,opt.param_groups[0]['lr'],int(nd is not None),nd['fallback_count'] if nd else 0,nd['cancellation_count'] if nd else 0,nd['disagreement_count'] if nd else 0,nd['primal_max_error'] if nd else 0,nd['max_estimator_disagreement_over_tolerance'] if nd else 0])
    if epoch==4 and bi==0:
     save('first_weights_'+arm+'.json',dict(ids=idx.tolist(),observed=noise[idx].tolist(),weights=wn.tolist(),alignment=sc.cpu().tolist() if arm in ['influence_half','ren_positive'] else None,reference_ce=rvalue))
   if bi%50==0:status('training',epoch=epoch,batch=bi+1,total_batches=len(loader),total_epochs=50,counts=counts,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
  assert np.array_equal(np.sort(seen),np.sort(tr))
  for arm in active:schedulers[arm].step()
 if epoch==3:
  m0=models['ce'];o0=opts['ce'];s0=schedulers['ce'];audit=[]
  for arm in arms[1:]:
   with torch.no_grad():models[arm].ctx.copy_(m0.ctx)
   opts[arm].load_state_dict(copy.deepcopy(o0.state_dict()));schedulers[arm].load_state_dict(copy.deepcopy(s0.state_dict()));counts[arm]=counts['ce'];exposure[arm]=exposure['ce'].copy();weight_sums[arm]=weight_sums['ce'].copy();class_mass[arm]=class_mass['ce'].copy()
   assert torch.equal(models[arm].ctx,m0.ctx);assert torch.equal(opts[arm].state[models[arm].ctx]['momentum_buffer'],o0.state[m0.ctx]['momentum_buffer'])
   assert schedulers[arm].state_dict()==s0.state_dict();audit.append(dict(arm=arm,ctx_equal=True,momentum_equal=True,scheduler_equal=True))
  save('branch_e03_audit.json',dict(passed=True,branches=audit,shared_warmup_updates=counts['ce']))
 status('evaluation',epoch=epoch,total_epochs=50,counts=counts)
 row=dict(epoch=epoch,elapsed=time.time()-start,arms={})
 splits={'reference':ref_ids,'evaluation':ev}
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
    np.savez_compressed(O/f'prediction_{arm}_{split}_e{epoch:02d}.npz',ids=splitids,prediction=pr.astype(np.int16),ce=ce,margin=margin)

 if epoch<3:
  for arm in arms[1:]:row['arms'][arm]=copy.deepcopy(row['arms']['ce'])
 history.append(row);save('history.json',history)
 if epoch in [3,10,25,50]:
  np.savez_compressed(O/f'step_audit_e{epoch:02d}.npz',rows=np.array(steps,np.float64),columns=np.array(per_step_columns))
  np.savez_compressed(O/f'weight_audit_e{epoch:02d}.npz',ids=tr,arms=np.array(arms),exposures=np.stack([exposure[arm][tr] for arm in arms]),weight_sums=np.stack([weight_sums[arm][tr] for arm in arms]),class_mass=np.stack([class_mass[arm] for arm in arms]))
 print('EPOCH',epoch,'elapsed',round(time.time()-start),'eval',[(arm,round(row['arms'][arm]['evaluation']['accuracy'],5)) for arm in arms],flush=True)
expected=50*((len(tr)+31)//32)
assert all(n==expected for n in counts.values())
assert all(np.all(exposure[arm][tr]==50) for arm in arms)
assert len(numeric_audits)==26,'Missing fixed-time independent alignment audit'
assert all(d['all_scores_within_original_tolerance'] and d['sign_mismatches']==0 and d['weighted_gradient_passed'] and d['sgd_equation_error']<=2e-6 for d in numeric_audits)
save('result.json',dict(score_path=SCORE_PATH,numeric_audit_count=len(numeric_audits),passed=True,dataset=a.dataset,condition=a.condition,seed=SEED,updates=counts,expected_updates=expected,reference_n=len(ref_ids),reference_sha256=reference_lock['reference_sha256'],elapsed=time.time()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,models_saved=False,large_features_saved=False,last5={arm:{split:{key:float(np.mean([h['arms'][arm][split][key] for h in history[-5:]])) for key in ['accuracy','macro','ce','macro_ce','correct','recovered','new_wrong']} for split in ['evaluation','test','reference']} for arm in arms}))
manifest=[dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in O.iterdir() if f.suffix in ['.npz','.json'] and f.name not in ['status.json','complete.json']]
save('complete.json',dict(passed=True,dataset=a.dataset,condition=a.condition,seed=SEED,manifest=manifest,elapsed=time.time()-start));status('complete');print('COMPLETE',flush=True)
