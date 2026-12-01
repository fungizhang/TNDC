from experiment_gpu import claim, ROOT
claim(1,'clothing_deep_diagnosis',22000,.95)
import json,time,gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image,ImageOps
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(4)
O=ROOT/'results/clothing_deep_diagnosis';O.mkdir(exist_ok=True)
B=Path('/home/zfj/NewEra/ExpResults/TNDC_R3/natural_ndc_clean_train')
b=torch.load(B/'clothing1m_natural_pairs_dinov2_protocol.pth',map_location='cpu',weights_only=False)
paths=b['image_paths']; y=np.asarray(b['clean_labels']); noisy=np.array(json.loads((B/'clothing1m_natural_noisy_labels.json').read_text()))
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
def save(name,v):
 (O/name).write_text(json.dumps(v,indent=2,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item()))
save('protocol.json',dict(seed=42,n=len(y),folds=5,reference='Other four folds; ground truth reference labels for oracle diagnostics only. Same folds for every arm.',distance='correlation and cosine',variants=['existing_L_clothingnorm_centercrop','L_imagenet_centercrop','L_imagenet_fullimage','G_imagenet_centercrop'],image_paths=paths,class_names=b['class_names']))

def evaluate(f,tag):
 f=f.cuda();N=len(y);C=14;result={}
 for metric in ['correlation','cosine']:
  norm=lambda a:F.normalize(a-a.mean(1,keepdim=True) if metric=='correlation' else a,dim=1)
  z=norm(f);pred={m:np.full(N,-1,dtype=np.int16) for m in ['centroid','knn1','knn5','knn15','noisy_knn5']}
  neighbors=np.empty((N,15),np.int32);confidence=np.zeros(N);centmargin=np.zeros(N)
  for fold,(tr,te) in enumerate(folds):
   refs=norm(torch.stack([f[tr[y[tr]==c]].mean(0) for c in range(C)]));sim=(z[te]@refs.T).cpu().numpy()
   pred['centroid'][te]=sim.argmax(1);sort=np.sort(sim,axis=1);centmargin[te]=sort[:,-1]-sort[:,-2]
   ref=z[tr].T.contiguous()
   for start in range(0,len(te),128):
    ix=te[start:start+128];nb=tr[(z[ix]@ref).topk(15,dim=1,sorted=True).indices.cpu().numpy()];neighbors[ix]=nb
    for name,k,labels in [('knn1',1,y),('knn5',5,y),('knn15',15,y),('noisy_knn5',5,noisy)]:
     labs=labels[nb[:,:k]];votes=(labs[:,:,None]==np.arange(C)).sum(1);tied=votes==votes.max(1,keepdims=True)
     pr=np.array([next(int(c) for c in labs[j] if tied[j,c]) for j in range(len(ix))]);pred[name][ix]=pr
     if name=='knn15':confidence[ix]=votes.max(1)/15
  stats={}
  for name,pr in pred.items():
   wc=(noisy!=y)&(pr==y);cw=(noisy==y)&(pr!=y)
   stats[name]=dict(accuracy=float((pr==y).mean()),wrong_to_correct=int(wc.sum()),correct_to_wrong=int(cw.sum()),clean_damaged_rate=float(cw.sum()/(noisy==y).sum()),wrong_fixed_rate=float(wc.sum()/(noisy!=y).sum()),per_class=[dict(c=c,n=int((y==c).sum()),accuracy=float((pr[y==c]==c).mean())) for c in range(C)])
  np.savez_compressed(O/f'{tag}_{metric}.npz',truth=y,noise=noisy,neighbors=neighbors,confidence15=confidence,centroid_margin=centmargin,**pred)
  result[metric]=stats
 save(f'{tag}_metrics.json',result);print('EVALUATED',tag,json.dumps({m:{k:v['accuracy'] for k,v in q.items()} for m,q in result.items()}),flush=True)
 del f,z;gc.collect();torch.cuda.empty_cache()

class Images(Dataset):
 def __init__(self,full=False):
  self.full=full;self.tail=T.Compose([T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))]);self.crop=T.Compose([T.Resize(256),T.CenterCrop(224)])
 def __len__(self):return len(paths)
 def __getitem__(self,i):
  with Image.open(paths[i]) as im:
   im=im.convert('RGB')
   if self.full:
    im=ImageOps.contain(im,(224,224),Image.Resampling.BICUBIC);canvas=Image.new('RGB',(224,224),(124,116,104));canvas.paste(im,((224-im.width)//2,(224-im.height)//2));im=canvas
   else:im=self.crop(im)
   return self.tail(im),i

if not (O/'existing_L_clothingnorm_centercrop_metrics.json').exists():evaluate(b['features'].float(),'existing_L_clothingnorm_centercrop')
for tag,arch,full in [('L_imagenet_centercrop','vitl',False),('L_imagenet_fullimage','vitl',True),('G_imagenet_centercrop','vitg',False)]:
 if (O/f'{tag}_metrics.json').exists():continue
 dest=O/f'{tag}_features.pth'
 if dest.exists():features=torch.load(dest,map_location='cpu',weights_only=False)['features']
 else:
  start=time.time();model=torch.hub.load('/home/zfj/projects/dinov2-main',f'dinov2_{arch}14_reg',source='local',pretrained=False)
  model.load_state_dict(torch.load(f'/home/zfj/models/dinov2_{arch}14_reg4_pretrain.pth',map_location='cpu',weights_only=False));model.eval().cuda()
  loader=DataLoader(Images(full),batch_size=32 if arch=='vitg' else 64,num_workers=4,pin_memory=True,shuffle=False);features=None
  with torch.inference_mode():
   for bi,(x,ids) in enumerate(loader):
    with torch.autocast('cuda',dtype=torch.float16):v=model(x.cuda(non_blocking=True)).float().cpu()
    if features is None:features=torch.empty((len(paths),v.shape[1]))
    features[ids]=v
    if bi%50==0:print('EXTRACT',tag,bi,len(loader),round(time.time()-start,1),flush=True)
  assert torch.isfinite(features).all();torch.save(dict(features=features,meta=dict(tag=tag,seconds=time.time()-start)),dest)
  del model;gc.collect();torch.cuda.empty_cache()
 evaluate(features,tag)
save('complete.json',dict(status='complete',time=time.time()))
print('COMPLETE',flush=True)
