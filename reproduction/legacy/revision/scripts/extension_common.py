"""Offline input manifests and reproducible pairing for the R4 extension."""
import json, hashlib, pickle, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013')
PROJECT=Path('/home/zfj/NewEra/Projects/TNDC-main')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));tmp.replace(path)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def cifar_data(name,rate):
    folder=Path('/home/zfj/dataset')/('cifar-10-batches-py' if name=='cifar10' else 'cifar-100-python')
    def read(n):
        with (folder/n).open('rb') as f:return pickle.load(f,encoding='latin1')
    if name=='cifar10':
        parts=[read(f'data_batch_{i}') for i in range(1,6)]
        x=np.concatenate([p['data'] for p in parts]);y=sum([p['labels'] for p in parts],[])
        te=read('test_batch');ty=te['labels'];names=read('batches.meta')['label_names']
    else:
        tr=read('train');x=tr['data'];y=tr['fine_labels'];te=read('test');ty=te['fine_labels'];names=read('meta')['fine_label_names']
    noise=folder/'noise_file'/f'{name}_idn_{rate:.1f}'
    corr=Path('/home/zfj/dataset/dino_mod')/name/f'dino_mod_labels_idn_{rate:.1f}.json'
    noisy=np.asarray(json.loads(noise.read_text()),dtype=np.int64);corrected=np.asarray(json.loads(corr.read_text()),dtype=np.int64)
    assert noisy.shape==corrected.shape==(50000,)
    assert noisy.min()>=0 and corrected.min()>=0 and max(noisy.max(),corrected.max())<len(names)
    return dict(images=x.reshape(-1,3,32,32).transpose(0,2,3,1),clean=np.array(y),noisy=noisy,corrected=corrected,
        test_images=te['data'].reshape(-1,3,32,32).transpose(0,2,3,1),test_labels=np.array(ty),names=[n.replace('_',' ') for n in names],
        provenance=dict(noisy_file=str(noise),noisy_sha256=sha(noise),corrected_file=str(corr),corrected_sha256=sha(corr),
          original_label_accuracy=float(np.mean(noisy==y)),corrected_label_accuracy=float(np.mean(corrected==y)),
          changed_labels=int(np.sum(noisy!=corrected)),policy='Use all 50000 original train images. Replace labels only; preserve all other controls. Fixed existing corruption across training seeds.'))

class ArrayDataset(Dataset):
    def __init__(self,images,labels,transform):self.images=images;self.labels=labels;self.transform=transform
    def __len__(self):return len(self.labels)
    def __getitem__(self,i):return self.transform(Image.fromarray(self.images[i])),int(self.labels[i]),i

def new_manifest(name):
    if name=='DTD':
        root=Path('/home/zfj/NewEra/Datasets/DTD/dtd');classes=sorted(p.name for p in (root/'images').iterdir() if p.is_dir())
        train=sorted((root/'labels/train1.txt').read_text().splitlines()+(root/'labels/val1.txt').read_text().splitlines())
        test=sorted((root/'labels/test1.txt').read_text().splitlines())
        assert len(classes)==47 and len(train)==3760 and len(test)==1880 and not set(train)&set(test)
        paths=[str(root/'images'/v) for v in train];labels=[classes.index(v.split('/')[0]) for v in train]
        names=[s+' texture' for s in classes]
        split='Official DTD split1 train+val (3760), test1 (1880) held out. No test images or labels enter correction.'
    elif name=='EuroSAT':
        root=Path('/home/zfj/NewEra/Datasets/VLMGeneratedLabelQualityDiagnosis/HCL_labels/EuroSAT/raw/2750')
        classes=sorted(p.name for p in root.iterdir() if p.is_dir());assert len(classes)==10
        paths=[];labels=[];test=[];val=[];rng=np.random.RandomState(42)
        for c,n in enumerate(classes):
            files=sorted(root.joinpath(n).glob('*.jpg'));assert len(files)>=2000
            ids=rng.permutation(len(files));a=int(.6*len(files));b=int(.8*len(files))
            paths.extend(str(files[i]) for i in sorted(ids[:a]));labels.extend([c]*a)
            val.extend(str(files[i]) for i in sorted(ids[a:b]));test.extend(str(files[i]) for i in sorted(ids[b:]))
        assert len(paths)==16200 and not set(paths)&(set(test)|set(val))
        names=['annual crop','forest','herbaceous vegetation','highway','industrial area','pasture','permanent crop','residential area','river','sea or lake']
        assert classes==['AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial','Pasture','PermanentCrop','Residential','River','SeaLake']
        split='Fixed stratified 60/20/20 split, seed42; 16200 train images. Validation and test images held out. Labels come from original class folders, not VLM-generated annotations.'
    elif name in ['Caltech101','Food101']:
        rng=np.random.RandomState(42);paths=[];labels=[];test=[];val=[]
        if name=='Caltech101':
            root=Path('/home/zfj/NewEra/Datasets/Caltech101/101_ObjectCategories')
            classes=sorted(p.name for p in root.iterdir() if p.is_dir() and p.name!='BACKGROUND_Google')
            pools={c:sorted(str(p) for p in (root/c).glob('*.jpg')) for c in classes}
            split='Custom class-stratified 60/20/20 split, seed42; background excluded; correction uses training subset only.'
        else:
            root=Path('/home/zfj/NewEra/Datasets/Food101/food-101')
            meta=json.loads((root/'meta/test.json').read_text());classes=sorted(meta)
            pools={c:sorted(str(root/'images'/(v+'.jpg')) for v in meta[c]) for c in classes}
            assert all(len(v)==250 for v in pools.values())
            split='Custom class-stratified 60/20/20 split of manually reviewed official test pool, seed42:150/50/50 per class. Original noisy train pool excluded. Correction-only study, not standard Food101 benchmark.'
        assert len(classes)==101
        for c,n in enumerate(classes):
            files=pools[n];ids=rng.permutation(len(files));a=int(.6*len(files));b=int(.8*len(files))
            paths.extend(files[i] for i in sorted(ids[:a]));labels.extend([c]*a)
            val.extend(files[i] for i in sorted(ids[a:b]));test.extend(files[i] for i in sorted(ids[b:]))
        assert not set(paths)&(set(val)|set(test))
        names=[c.replace('_',' ').lower() for c in classes]
    else:raise ValueError(name)
    assert len(set(paths))==len(paths) and all(Path(p).is_file() for p in paths)
    return dict(dataset=name,image_paths=paths,clean_labels=labels,class_names=names,original_class_names=classes,split=split)
