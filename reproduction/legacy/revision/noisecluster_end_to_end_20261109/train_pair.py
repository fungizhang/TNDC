"""Continue the existing E4 epoch80 checkpoint. Paired target replacement, no new model files."""
import os,sys,json,csv,pickle,time,random,hashlib,copy,math,subprocess,argparse
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=1);p.add_argument('--smoke',action='store_true');a=p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu);os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
BASE=Path('/home/zfj/projects/paper1/TNDC-main');ROOT=BASE/'revision4_20261013';SRC=ROOT/'results/E4';OUT=ROOT/'noisecluster_end_to_end_20261109'/('smoke' if a.smoke else 'paired');OUT.mkdir(parents=True,exist_ok=True)
def dump(obj,path):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,path)
def guard(start=False):
 used=0;owners=[]
 for row in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
  pid,mem=row.split(',');user=subprocess.run(['ps','-o','user=','-p',pid.strip()],capture_output=True,text=True).stdout.strip();owners.append([int(pid),user,int(mem)])
  if user=='zfj':used+=int(mem)
 hour=datetime.now(ZoneInfo('Asia/Shanghai')).hour
 if 8<=hour<22 and used+(7500 if start else 0)>49152:raise RuntimeError('zfj daytime memory budget unavailable')
 if start:
  free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
  assert free>=8500,'Insufficient free memory'
  dump(dict(zfj_mib=used,owners=owners,gpu=a.gpu,free_mib=free),OUT/'gpu_audit.json')
guard(True)
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from PIL import Image
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.30)
torch.backends.cudnn.benchmark=True
sys.path.insert(0,str(ROOT/'vendor/NoiseCluster/common'));from ResNet import ResNet34
def seed(n):random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
base=Path('/home/zfj/dataset/cifar-100-python')
with (base/'train').open('rb') as f:raw=pickle.load(f,encoding='bytes')
with (base/'test').open('rb') as f:test=pickle.load(f,encoding='bytes')
with (base/'meta').open('rb') as f:meta=pickle.load(f,encoding='bytes')
images=raw[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1);clean=np.array(raw[b'fine_labels']);names=[x.decode() for x in meta[b'fine_label_names']]
testimages=test[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1);testy=np.array(test[b'fine_labels'])
previous=json.loads((SRC/'protocol.json').read_text());noise_path=base/'noise_file/cifar100_idn_0.6';assert hashlib.sha256(noise_path.read_bytes()).hexdigest()==previous['noise_sha256'];noisy=np.array(json.loads(noise_path.read_text()))
tn_path=Path(previous['tndc_output']);assert hashlib.sha256(tn_path.read_bytes()).hexdigest()==previous['tndc_sha256'];tn=np.array(json.loads(tn_path.read_text()))
nc=np.load(SRC/'NoiseCluster_trained_predictions.npz');nc_labels=nc['labels'].astype(np.int64);mask=nc['retained'];indices=np.flatnonzero(mask);ndc=json.loads((SRC/'noise_audit.json').read_text());ndcids=ndc['ndc_ids'];matrix=np.array(ndc['transition_counts_observed_by_true'])
ckpath=SRC/'latest_feature_checkpoint.pt';state=torch.load(ckpath,map_location='cpu',weights_only=False);assert state['epoch']==80
assert not (OUT/'history.json').exists(),'No overwriting previous numerical results'
protocol=dict(seed=42,dataset='CIFAR100',noise='same saved IDN60 as table R8',training_pool=50000,shared_retained_samples=len(indices),total_schedule_epochs=300,shared_first_epochs=80,correction_epoch=81,continuation_training_epochs=219,primary='fixed final epoch300 test accuracy',secondary='mean test accuracy of epochs291 to300',test_used_for='reporting only, no checkpoint selection or tuning',arms=['NoiseCluster native labels','TNDC targets replacing native correction'],matched=['same epoch80 model and SGD momentum','same NoiseCluster retained image mask','same sample order and augmentation','same class-balanced CE rule, weights recomputed for each label set'],backbone='official CIFAR ResNet34,100 classes',batch=128,lr=.02,eta_min=.0002,momentum=.9,weight_decay=.0005,schedule='original cosine300; epoch81 correction only, no optimizer step',checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),noise_sha256=previous['noise_sha256'],tndc_sha256=previous['tndc_sha256'],adaptations=['100 fine classes and IDN instead of20 superclass SDN','reuse existing full50k E4 stage, not original90/10 split','fixed final evaluation instead of selection with held-out noisy validation'],model_storage='no new model files; existing epoch80 checkpoint read only',smoke=a.smoke)
dump(protocol,OUT/'protocol.json')
# NDC mapping uses observed training classes; test class metrics use the corresponding true class ID.
rows=[];preds={'Original':noisy,'NoiseCluster':nc_labels,'NoiseCluster_DINO_fixed':np.load(SRC/'NoiseCluster_DINO_fixed_predictions.npz')['labels'],'TNDC':tn}
clusters=json.loads((SRC/'NoiseCluster_trained_clusters.json').read_text())
for c in range(100):
 m=noisy==c;wrong=matrix[c].copy();wrong[c]=-1;dominant=int(wrong.argmax());largest=[r for r in clusters if r['observed_class']==c and r['largest']]
 row=dict(class_id=c,class_name=names[c],is_ndc=c in ndcids,n=int(m.sum()),target_true_n=int(matrix[c,c]),dominant_wrong_id=dominant,dominant_wrong_name=names[dominant],dominant_wrong_n=int(wrong[dominant]),retained_n=int((m&mask).sum()),largest_cluster_n=largest[0]['size'] if largest else 0,largest_cluster_target_proportion=largest[0]['target_proportion'] if largest else None,largest_cluster_dominant_true_classes=str(largest[0]['dominant_true_classes']) if largest else '')
 for key,labels in preds.items():
  row[key+'_accuracy']=float((labels[m]==clean[m]).mean()*100);row[key+'_wrong_to_correct']=int((m&(noisy!=clean)&(labels==clean)).sum());row[key+'_correct_to_wrong']=int((m&(noisy==clean)&(labels!=clean)).sum())
 rows.append(row)
def csvsave(rows,path):
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
csvsave(rows,OUT/'all_class_correction_mapping.csv');csvsave([r for r in rows if r['is_ndc']],OUT/'NDC_class_correction_mapping.csv')
tf=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize((.507,.487,.441),(.267,.256,.276))]);ev=transforms.Compose([transforms.ToTensor(),transforms.Normalize((.507,.487,.441),(.267,.256,.276))])
class Data(Dataset):
 def __init__(self,labels,ix,epoch=0,test=False):self.labels=labels;self.ix=ix;self.epoch=epoch;self.test=test
 def __len__(self):return len(self.ix)
 def __getitem__(self,j):
  i=int(self.ix[j]);random.seed(42+self.epoch*50003+i);np.random.seed(42+self.epoch*50003+i);torch.manual_seed(42+self.epoch*50003+i)
  x=(ev if self.test else tf)(Image.fromarray((testimages if self.test else images)[i]));return x,int(self.labels[i])
def loader(ds,batch=128,drop=False):return DataLoader(ds,batch_size=batch,shuffle=False,num_workers=4,pin_memory=True,drop_last=drop)
seed(42);arms={}
for name,labels in [('NoiseCluster',nc_labels),('TNDC',tn)]:
 model=ResNet34(num_classes=100).cuda();model.load_state_dict(state['model']);opt=torch.optim.SGD(model.parameters(),lr=.02,momentum=.9,weight_decay=5e-4);opt.load_state_dict(copy.deepcopy(state['optimizer']))
 counts=np.bincount(labels[indices],minlength=100);weights=np.divide(counts.mean(),counts,out=np.zeros(100,dtype=np.float64),where=counts>0)
 arms[name]=dict(model=model,opt=opt,labels=labels,criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,device='cuda',dtype=torch.float32)))
 dump(dict(class_counts=counts.tolist(),class_weights=weights.tolist()),OUT/(name+'_class_weights.json'))
for key in arms['NoiseCluster']['model'].state_dict():assert torch.equal(arms['NoiseCluster']['model'].state_dict()[key],arms['TNDC']['model'].state_dict()[key])
model=arms['NoiseCluster']['model'];model.eval();head=model.linear;model.linear=torch.nn.Identity()
with torch.no_grad():
 x=torch.stack([ev(Image.fromarray(im)) for im in images[:256]]).cuda();features=model(x).cpu().numpy()
model.linear=head
saved=np.load(SRC/'trained_features.npy',mmap_mode='r')[:256]
assert np.array_equal(features,saved),'Epoch80 checkpoint does not reproduce R8 trained features at original extraction batch256'
del features,saved,x;torch.cuda.empty_cache()
print('R8_CHECKPOINT_FEATURE_ALIGNMENT_PASSED',flush=True)
del state
@torch.no_grad()
def evaluate(model):
 model.eval();pred=[];ys=testy[:256] if a.smoke else testy
 for x,y in loader(Data(testy,np.arange(len(ys)),test=True),256):pred.extend(model(x.cuda()).argmax(1).cpu().tolist())
 pred=np.array(pred);perclass=[float((pred[ys==c]==ys[ys==c]).mean()*100) if (ys==c).any() else None for c in range(100)]
 return dict(accuracy=float((pred==ys).mean()*100),per_class_accuracy=perclass),pred
history=[];begin=time.time();end=83 if a.smoke else 300
for epoch in range(81,end):
 guard();order=np.random.default_rng(42+epoch).permutation(indices);order=order[:512] if a.smoke else order;digest=hashlib.sha256(order.tobytes()).hexdigest();epoch_results={}
 for name,arm in arms.items():
  model=arm['model'];opt=arm['opt'];model.train();seed(42+epoch);lr=.0002+(.02-.0002)*(1+math.cos(math.pi*epoch/300))/2
  for group in opt.param_groups:group['lr']=lr
  start=time.time();loss_sum=0;n=0
  for x,y in loader(Data(arm['labels'],order,epoch),128,True):
   opt.zero_grad(set_to_none=True);loss=arm['criterion'](model(x.cuda()),y.cuda());assert torch.isfinite(loss);loss.backward();opt.step();loss_sum+=float(loss.detach())*len(y);n+=len(y)
  trainsec=time.time()-start;metrics,pred=evaluate(model);record=dict(epoch=epoch+1,method=name,loss=loss_sum/n,train_seconds=trainsec,total_seconds=time.time()-start,lr=lr,sampling_sha256=digest,**metrics);history.append(record);epoch_results[name]=record
  dump(history,OUT/'history.json');print(json.dumps({k:v for k,v in record.items() if k!='per_class_accuracy'}),flush=True)
  if epoch==end-1:np.savez_compressed(OUT/(name+'_final_predictions.npz'),predictions=pred,targets=testy[:len(pred)])
 dump(dict(status='running',completed_epoch=epoch+1,elapsed_seconds=time.time()-begin,remaining_hours=(time.time()-begin)/(epoch-80)*(end-epoch-1)/3600,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20),OUT/'status.json')
summary={}
for name in arms:
 h=[r for r in history if r['method']==name];summary[name]=dict(final_accuracy=h[-1]['accuracy'],last10_mean_accuracy=float(np.mean([r['accuracy'] for r in h[-10:]])),last10_count=len(h[-10:]),final_per_class_accuracy=h[-1]['per_class_accuracy'])
finalrows=[]
for row in rows:
 c=row['class_id'];rr={k:row[k] for k in ['class_id','class_name','is_ndc','dominant_wrong_name']}
 for name in arms:rr[name+'_test_accuracy']=summary[name]['final_per_class_accuracy'][c]
 x=rr['NoiseCluster_test_accuracy'];y=rr['TNDC_test_accuracy'];rr['gain_pp']=None if x is None or y is None else y-x;finalrows.append(rr)
csvsave(finalrows,OUT/'all_class_test_accuracy.csv');csvsave([r for r in finalrows if r['is_ndc']],OUT/'NDC_corresponding_class_test_accuracy.csv')
dump(dict(status='smoke_passed' if a.smoke else 'complete',results=summary,elapsed_seconds=time.time()-begin),OUT/'final.json');dump(dict(status='complete',peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20),OUT/'status.json')
