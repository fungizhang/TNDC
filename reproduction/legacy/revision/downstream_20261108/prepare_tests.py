"""Build independent test manifests without changing existing correction inputs."""
from common import *
import numpy as np
from PIL import Image
base=Path('/mnt/zfj/NewEra/Datasets/NLL_IDN_20261019')
reports=[]
for name in ['Food101','UCF101','OxfordPets']:
 src=ROOT/'results/E6'/f'E6_{name}_0.4/manifest.json';m=json.loads(src.read_text());paths=[];labels=[]
 if name=='Food101':
  r=Path('/home/zfj/NewEra/Datasets/Food101/food-101');meta=json.loads((r/'meta/test.json').read_text());classes=sorted(meta);rng=np.random.RandomState(42);train=[]
  for c,cl in enumerate(classes):
   fs=sorted(str(r/'images'/(v+'.jpg')) for v in meta[cl]);ids=rng.permutation(len(fs));a=int(.6*len(fs));b=int(.8*len(fs))
   train.extend(fs[i] for i in sorted(ids[:a]));paths.extend(fs[i] for i in sorted(ids[b:]));labels.extend([c]*(len(fs)-b))
  assert train==m['image_paths'];assert [s.replace('_',' ').lower() for s in classes]==m['class_names']
  split='Fixed seed42 class-stratified 60/20/20 of reviewed official test pool. Existing 15150 training images preserved; 5050 held-out test images. NOT standard Food101 full benchmark.'
 elif name=='UCF101':
  r=base/'ucf/UCF-101-midframes';s=json.loads((base/'ucf_splits.json').read_text())
  assert [str(r/v[0]) for v in s['train']]==m['image_paths']
  for rel,y,cl in s['test']:
   assert m['class_names'][y].replace(' ','_').lower()==cl.lower();paths.append(str(r/rel));labels.append(y)
  split='Existing CoOp split_zhou_UCF101 train preserved; official corresponding test middle frames, no test leakage.'
 else:
  f=HERE/'inputs/pets_test.parquet'
  if not f.exists():reports.append(dict(dataset=name,status='waiting_for_offline_test_upload'));continue
  assert sha(f)=='0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754'
  import pyarrow.parquet as pq
  tb=pq.read_table(f);metadata=json.loads(tb.schema.metadata[b'huggingface'])
  features=metadata['info']['features'];names=features['label']['names']
  assert [n.replace('_',' ').lower() for n in names]==m['class_names']
  target=HERE/'inputs/pets_test_images';target.mkdir(exist_ok=True)
  rows=tb.to_pylist()
  for i,row in enumerate(rows):
   p=target/f'{i}.image';b=row['image']['bytes']
   if not p.exists():p.write_bytes(b)
   paths.append(str(p));labels.append(row['label'])
  assert len(paths)==3669
  # Verify actual encoded image disjointness, not just distinct paths.
  train_hashes={sha(p) for p in m['image_paths']};assert not train_hashes&{sha(p) for p in paths}
  split='timm/oxford-iiit-pet official test, 3669 images; existing official train 3680 preserved; encoded train/test hashes disjoint.'
 assert not set(paths)&set(m['image_paths']);assert len(paths)==len(labels)
 for p in paths:
  assert Path(p).is_file(),p
  with Image.open(p) as im:im.verify()
 save(HERE/'inputs'/f'{name}_test.json',dict(paths=paths,labels=labels,class_names=m['class_names'],split=split))
 reports.append(dict(dataset=name,status='ready',train_n=len(m['image_paths']),test_n=len(paths),split=split))
save(HERE/'test_audit.json',reports);print(json.dumps(reports,indent=2))
