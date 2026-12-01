"""Matched DSS / DSPT training. No server network access, no test-set model selection."""
import argparse
p=argparse.ArgumentParser();p.add_argument('--method',choices=['DSS','DSPT'],required=True);p.add_argument('--dataset',choices=['cifar10','cifar100'],required=True);p.add_argument('--rate',type=float,required=True);p.add_argument('--condition',choices=['original','tndc'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
from experiment_gpu import claim,ROOT
tag=f'{a.method}_{a.dataset}_idn{a.rate:.1f}_{a.condition}_s{a.seed}'+('_smoke' if a.smoke else '')
guard=claim(a.gpu,tag,14000 if a.method=='DSS' else 16000,.55 if a.method=='DSS' else .70)
import sys,json,time,hashlib,importlib.util,types,gc
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from extension_common import cifar_data,ArrayDataset,seed_all,sha,save
assert a.rate in [.4,.6]
out=ROOT/'results/E7'/tag;out.mkdir(parents=True,exist_ok=True)
if (out/'protocol.json').exists():raise RuntimeError('Refusing to overwrite existing experiment')
data=cifar_data(a.dataset,a.rate);k=len(data['names']);ys=data['noisy'] if a.condition=='original' else data['corrected']
if a.smoke:
    data['images']=data['images'][:512];ys=ys[:512];data['test_images']=data['test_images'][:128];data['test_labels']=data['test_labels'][:128]
n=len(ys);seed_all(a.seed);start=time.time()

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def weights_hash(model):
    h=hashlib.sha256()
    for name,v in model.state_dict().items():h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

if a.method=='DSS':
    source=ROOT/'vendor/DSS-main'
    net=module('dss_preresnet',source/'model/PreResNet.py');sel=module('dss_selector',source/'model/SampleSelector.py')
    model=net.PreActResNet(net.PreActBlock,[2,2,2,2],num_classes=k).cuda()
    epochs=3 if a.smoke else 150;warmup=2 if a.smoke else 30;bs=128
    opt=torch.optim.SGD(model.parameters(),lr=.02,momentum=.9,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[80],gamma=.1)
    args=types.SimpleNamespace(device='cuda',n_samples=n,num_classes=k,n_epoch=epochs,alpha=.1,MDA=True,prior_decay=.99)
    # Ground truth is not needed by the official selector. Supply condition labels instead.
    selector=sel.DSS(args,torch.tensor(ys),torch.tensor(ys))
    clean_mask=torch.ones(n,dtype=torch.bool,device='cuda');ignore=torch.zeros(n,k,dtype=torch.bool,device='cuda')
    mean,std=((.4914,.4822,.4465),(.2023,.1994,.2010)) if k==10 else ((.5071,.4867,.4408),(.2675,.2565,.2761))
    train_tf=T.Compose([T.RandomCrop(32,padding=4),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
    # The official standard DSS trainer consumes only the weak view. Skip the unused strong view.
    test_tf=T.Compose([T.ToTensor(),T.Normalize(mean,std)])
    protocol=dict(method='DSS, standard BASE+MDA+CCS, not DSS+',implementation='Official PreResNet and DSS selector classes unchanged; training update follows official _train_epoch',
      epochs=epochs,warmup=warmup,batch_size=bs,lr=.02,momentum=.9,weight_decay=.001,alpha=.1,prior_decay=.99,
      adaptations='All50000 matched images, no clean validation split or early stopping; primary last10 test accuracy as official reporting. Skip unused strong augmentation. Reuse manuscript corruption rather than generating new official noise.',
      source_hashes={str(f.relative_to(source)):sha(f) for f in [source/'model/PreResNet.py',source/'model/SampleSelector.py',source/'algorithm/dynamic_sample_selection.py']})
else:
    # Reuse the unmodified OpenAI CLIP implementation bundled by official DeFT.
    source=ROOT/'vendor/DeFT-main/model';sys.path.insert(0,str(source));from clip import clip
    weights='/home/zfj/NewEra/Models/clip/ViT-B-16.pt'
    assert sha(weights)=='5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
    clip_model,_=clip.load(weights,device='cpu',jit=False);clip_model=clip_model.float().cuda().eval()
    for param in clip_model.parameters():param.requires_grad_(False)
    class DSPT(nn.Module):
        def __init__(self,base,names):
            super().__init__();self.base=base;self.ctx=nn.Parameter(torch.empty(16,base.ln_final.weight.shape[0],device='cuda'));nn.init.normal_(self.ctx,std=.02)
            tokens=clip.tokenize([' '.join(['X']*16)+' '+name+'.' for name in names]).cuda()
            with torch.no_grad():emb=base.token_embedding(tokens)
            self.register_buffer('tokens',tokens);self.register_buffer('prefix',emb[:,:1]);self.register_buffer('suffix',emb[:,17:])
        def text_features(self):
            base=self.base;x=torch.cat([self.prefix,self.ctx[None].expand(k,-1,-1),self.suffix],1)
            x=x+base.positional_embedding;x=base.transformer(x.permute(1,0,2)).permute(1,0,2);x=base.ln_final(x)
            x=x[torch.arange(k,device=x.device),self.tokens.argmax(-1)]@base.text_projection
            return F.normalize(x,dim=-1)
        def forward(self,x):
            with torch.no_grad():visual=F.normalize(self.base.encode_image(x),dim=-1)
            return self.base.logit_scale.exp()*visual@self.text_features().t()
        def train(self,mode=True):
            super().train(mode);self.base.eval();return self
    model=DSPT(clip_model,data['names']).cuda();epochs=2 if a.smoke else 50;bs=32
    opt=torch.optim.SGD([model.ctx],lr=.002,momentum=.9,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=0)
    mean=(.48145466,.4578275,.40821073);std=(.26862954,.26130258,.27577711)
    train_tf=T.Compose([T.RandomResizedCrop(224,scale=(.08,1.),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
    test_tf=T.Compose([T.Resize(224,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor(),T.Normalize(mean,std)])
    assert [name for name,v in model.named_parameters() if v.requires_grad]==['ctx']
    # Verify Eq3 and its autograd against the explicit two-normalization formula.
    zz=torch.randn(7,k,device='cuda',dtype=torch.float64,requires_grad=True);yy=torch.arange(7,device='cuda')%k
    loss1=F.cross_entropy(zz.softmax(-1),yy);loss2=-zz.softmax(-1).softmax(-1)[torch.arange(7),yy].log().mean()
    g1=torch.autograd.grad(loss1,zz,retain_graph=True)[0];g2=torch.autograd.grad(loss2,zz)[0]
    assert torch.allclose(loss1,loss2,atol=1e-12) and torch.allclose(g1,g2,atol=1e-12)
    protocol=dict(method='DSPT',implementation='Paper-based reproduction, not author code. CoOp shared16token prompt at end, class names from CIFAR metadata, original CLIP transformer.',
      paper='https://proceedings.mlr.press/v306/li26er.html',equation='cross_entropy(softmax(CLIP_logits), observed_label)',
      epochs=epochs,batch_size=bs,lr=.002,scheduler='cosine to0',prompt_tokens=16,trainable_parameters=model.ctx.numel(),
      backbone='Frozen CLIP ViT-B/16, visual and text encoders, projection and logit_scale frozen',
      reproduced_from_paper='All train data, random shared16-token prompt,50epochs,batch32,lr.002,cosine,last5epoch mean',
      implementation_choices_not_explicit_in_paper='SGD momentum.9 weight_decay.0005; CoOp image augmentation; fp32 weights with autocast and GradScaler; no LR warmup; CIFAR IDN is a new evaluation domain',
      weights=weights,weights_sha256=sha(weights),loss_and_gradient_check='passed float64',official_DSPT_code_available=False)
    del zz,yy,g1,g2,loss1,loss2

protocol.update(dataset=a.dataset,noise_rate=a.rate,seed=a.seed,condition=a.condition,smoke=a.smoke,inputs=data['provenance'],guard=guard,initial_weights_sha256=weights_hash(model),
    test_policy='Test set used only for reporting. No test-based early stopping, hyperparameter tuning, or checkpoint selection.',source_runner_sha256=sha(__file__))
save(out/'protocol.json',protocol)
train=ArrayDataset(data['images'],ys,train_tf);test=ArrayDataset(data['test_images'],data['test_labels'],test_tf)
# Reset augmentation/shuffle RNG after model construction for identical pairing.
seed_all(a.seed);gen=torch.Generator().manual_seed(a.seed)
loader=DataLoader(train,batch_size=bs,shuffle=True,num_workers=4,pin_memory=True,generator=gen,persistent_workers=True)
test_loader=DataLoader(test,batch_size=bs*2,shuffle=False,num_workers=4,pin_memory=True)
scaler=torch.amp.GradScaler('cuda');history=[];recorded=False

@torch.no_grad()
def test_accuracy():
    model.eval();hits=0;total=0
    for x,y,_ in test_loader:
        with torch.autocast('cuda',dtype=torch.float16):logits=model(x.cuda(non_blocking=True))
        assert torch.isfinite(logits).all();hits+=int((logits.argmax(1).cpu()==y).sum());total+=len(y)
    return 100*hits/total

for epoch in range(epochs):
    t=time.time();model.train();loss_sum=0;count=0
    for step,(x,y,idx) in enumerate(loader):
        if not recorded:
            save(out/'first_batch.json',dict(indices=idx.tolist(),images_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest()));recorded=True
        x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);idx=idx.cuda();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(x)
            if a.method=='DSS':
                selector.update(idx,logits.softmax(-1).detach(),epoch)
                logits=logits.masked_fill(ignore[idx],-torch.inf)
                losses=F.cross_entropy(logits,y,reduction='none');loss=torch.where(clean_mask[idx],losses,torch.zeros_like(losses)).mean()
            else:loss=F.cross_entropy(logits.float().softmax(-1),y)
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite training loss epoch{epoch} step{step}')
        scaler.scale(loss).backward();scaler.step(opt);scaler.update();loss_sum+=loss.item()*len(y);count+=len(y)
        if a.smoke and step>=2:break
    scheduler.step()
    if a.method=='DSS' and epoch+1>=warmup:clean_mask,ignore=selector.select_clean_labels(epoch)
    acc=test_accuracy();row=dict(epoch=epoch+1,accuracy=acc,mean_loss=loss_sum/count,seconds=time.time()-t,elapsed_seconds=time.time()-start)
    if a.method=='DSS':row.update(selected=int(clean_mask.sum()),ignored_candidates=int(ignore.sum()))
    history.append(row)
    with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print('EPOCH',json.dumps(row),flush=True)
    save(out/'progress.json',row)
window=10 if a.method=='DSS' else 5
save(out/'result.json',dict(status='complete',method=a.method,dataset=a.dataset,rate=a.rate,condition=a.condition,seed=a.seed,smoke=a.smoke,primary_accuracy=float(np.mean([r['accuracy'] for r in history[-window:]])),averaging_last_epochs=min(window,len(history)),final_accuracy=history[-1]['accuracy'],elapsed_seconds=time.time()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
torch.save(model.state_dict() if a.method=='DSS' else {'ctx':model.ctx.detach().cpu()},out/'final_weights.pth')
print('TRAINING_COMPLETE',tag,flush=True)
