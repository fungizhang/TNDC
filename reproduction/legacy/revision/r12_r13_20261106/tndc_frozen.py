"""Eight fixed DTD/EuroSAT IDN settings. Correction only, no downstream fitting."""
import argparse
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=1);p.add_argument('--dataset',choices=['StanfordCars','OxfordPets','Flowers102','FGVCAircraft','UCF101'],required=True);p.add_argument('--rate',type=float,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
from experiment_gpu import claim,ROOT,PROJECT
tag=f'E6_{a.dataset}_{a.rate:.1f}'+('_smoke' if a.smoke else '')
guard=claim(a.gpu,tag,22000,.90)
import sys,time,gc,json,io,contextlib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset,DataLoader
from scipy.stats import truncnorm
from extension_common import new_manifest,sha,save,seed_all
from correction_metrics import evaluate
assert a.rate in [.2,.4,.6,.8]
out=ROOT/'results/E6'/tag;out.mkdir(parents=True,exist_ok=True)
if (out/'result.json').exists():raise RuntimeError('Completed output exists')
if (out/'protocol.json').exists():raise RuntimeError('Partial output exists; inspect before retry')
manifest=new_manifest(a.dataset)
if a.smoke:
    ids=sum([[i for i,y in enumerate(manifest['clean_labels']) if y==c][:16] for c in range(4)],[])
    for key in ['image_paths','clean_labels']:manifest[key]=[manifest[key][i] for i in ids]
    for key in ['class_names','original_class_names']:manifest[key]=manifest[key][:4]
paths=manifest['image_paths'];clean=np.array(manifest['clean_labels']);names=manifest['class_names'];k=len(names);n=len(paths)
save(out/'manifest.json',manifest);seed_all(42);start=time.time()
protocol=dict(dataset=a.dataset,rate=a.rate,noise_seed=42,correction_seed=42,manifest_sha256=sha(out/'manifest.json'),
    noise='Original class-specific random-linear-map IDN construction on RGB images resized to32x32 with bilinear interpolation, raw CHW pixels0..255, truncated-normal flip probability std0.1; no seed or class selection',
    TNDC='R3 core; frozen DINOv2 ViT-L/14 reg4; Qwen2.5-VL7B; K10,N5,tau0.4,mcs5,correlation,M1000,top_ratio0.9,open percentile95,no per-class alpha; same parameters across all datasets and noise settings',
    scope='TNDC correction only. Overall/NDC/nonNDC correction accuracy, harmful and beneficial transitions, retention. No downstream training.',
    truth='Used only for synthetic noise generation and reporting; never in semantic selection or parameter choice',execution_placement='Automatic CPU weight offload with GPU model-weight budget 12GiB; original image, dtype, prompt and decoding unchanged',guard=guard,smoke=a.smoke)
save(out/'protocol.json',protocol)
rng=np.random.RandomState(42);flip=truncnorm.rvs(-a.rate/.1,(1-a.rate)/.1,loc=a.rate,scale=.1,size=n,random_state=rng)
prob=np.empty((n,k),np.float32)
for c in range(k):
    ids=np.flatnonzero(clean==c);pixels=[]
    for i in ids:
        with Image.open(paths[i]) as im:pixels.append(np.asarray(im.convert('RGB').resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1).reshape(-1))
    x=torch.from_numpy(np.stack(pixels)).cuda();w=torch.from_numpy(rng.randn(3072,k).astype(np.float32)).cuda();logits=x@w;logits[:,c]=-torch.inf
    f=torch.tensor(flip[ids],dtype=torch.float32,device='cuda');q=logits.softmax(1)*f[:,None];q[:,c]+=1-f;prob[ids]=q.cpu().numpy()
noisy=np.array([rng.choice(k,p=v.astype(np.float64)/v.sum(dtype=np.float64)) for v in prob]);save(out/'noisy_labels.json',noisy.tolist())
del x,w,logits,q,prob,pixels;torch.cuda.empty_cache()
cache=ROOT/'results/E6'/f'{a.dataset}_features{"_smoke" if a.smoke else ""}.pth'
tf=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
class Images(Dataset):
    def __len__(self):return n
    def __getitem__(self,i):
        with Image.open(paths[i]) as im:return tf(im.convert('RGB')),i
if cache.exists():
    ck=torch.load(cache,map_location='cpu',weights_only=False);assert ck['image_paths']==paths and torch.equal(ck['clean_labels'],torch.from_numpy(clean));features=ck['features'];del ck
else:
    model=torch.hub.load('/home/zfj/projects/dinov2-main','dinov2_vitl14_reg',source='local',pretrained=False)
    model.load_state_dict(torch.load('/home/zfj/models/dinov2_vitl14_reg4_pretrain.pth',map_location='cpu',weights_only=True));model=model.cuda().eval();features=torch.empty(n,1024)
    with torch.inference_mode():
        for step,(x,ids) in enumerate(DataLoader(Images(),batch_size=16,num_workers=4,shuffle=False,pin_memory=True)):
            with torch.autocast('cuda',dtype=torch.float16):features[ids]=model(x.cuda()).float().cpu()
            if step%100==0:print('FEATURES',step,n,flush=True)
    assert torch.isfinite(features).all();torch.save(dict(features=features,clean_labels=torch.from_numpy(clean),image_paths=paths),cache.with_suffix('.tmp'));cache.with_suffix('.tmp').replace(cache)
    del model,x;gc.collect();torch.cuda.empty_cache()
sys.path.insert(0,str(PROJECT));import TNDC_mod_labels_mllm as core
args=core.build_parser().parse_args([]);args.dataset_name=a.dataset.lower();args.noise_mode='idn';args.noise_ratio=a.rate;args.seed=42
args.K=10;args.N=5;args.threshold=.4;args.min_representative_samples=1000;args.top_ratio=.9;args.min_cluster_size=5;args.cluster_metric='correlation';args.open_set_percentile=95.;args.per_class_alpha='none'
args.mllm_path='/home/zfj/models/Qwen2.5-VL-7B-Instruct';args.save_dir=str(out/'tndc');args.tag=tag
core.set_seed(42);core.COUNT=core.Counters();arbiter=core.MLLMArbiter(args.mllm_path,max_new_tokens=16,prompt_template='default')
judge=arbiter.judge;errors=[];jf=(out/'semantic_judgments.jsonl').open('w')
def recorded(image,class_name):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):result=judge(image,class_name)
    text=buf.getvalue()
    if text:print(text,flush=True)
    if '[MLLM ERROR]' in text:raise RuntimeError('Invalid MLLM inference; abort without accepting partial results: '+text)
    jf.write(json.dumps(dict(class_name=class_name,answer=bool(result),error=text if '[MLLM ERROR]' in text else None))+'\n');jf.flush();return result
arbiter.judge=recorded
feats=features.cuda();ys=torch.from_numpy(noisy).cuda();truth=torch.from_numpy(clean).cuda()
stats,_,reps=core.hdbscan_cluster_analysis(feats,ys,truth,names,paths,arbiter,args,np.random.default_rng(42))
metrics,pred,reject=core.reassign_labels_by_centroid(feats,ys,truth,reps,args,torch.device('cuda:0'))
core.COUNT.total_time=time.time()-start;core.save_outputs(args,pred,reject,metrics,stats,core.analyze_noise_class_accuracy(truth,ys,k));jf.close()
save(out/'TNDC_labels.json',np.asarray(pred).tolist());save(out/'rejected.json',np.asarray(reject).tolist())
summary=evaluate(out,clean,noisy,{'Original':noisy,'TNDC':pred},names,{'TNDC':~np.asarray(reject,dtype=bool)})
save(out/'result.json',dict(status='complete' if not errors else 'invalid_mllm_errors',elapsed_seconds=time.time()-start,groups=summary['groups'],audit=summary['audit'],mllm_errors=errors,smoke=a.smoke))
if errors:raise RuntimeError('MLLM inference errors: results invalid, inspect log')
print('CORRECTION_COMPLETE',tag,flush=True)
