"""CPU-only CIFAR10N/100N loading and fixed group-disjoint split construction."""
from pathlib import Path
import hashlib,json,pickle
import numpy as np
import torch

PROMPT=Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013/scripts/train_extension_pair.py')
EXPECTED_PROMPT='28e718da5bed37e9ef5fbf5186e45d7fe6dce8c5fbd5f33a27d9517c1fcceb0f'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_data(dataset):
    assert dataset in ['cifar100n','cifar10n']
    assert sha(PROMPT)==EXPECTED_PROMPT
    if dataset=='cifar100n':
        data=Path('/home/zfj/dataset/cifar-100-python');human_path=data/'CIFAR-100_human.pt'
        inp={p.name:sha(p) for p in [data/'train',data/'test',data/'meta',human_path]}
        assert inp[human_path.name]=='3ca5e261fcff3a50f5c19044daa342e6b5392eb0ef70c5b9761766f5f9c68192'
        tr=pickle.loads((data/'train').read_bytes(),encoding='latin1');te=pickle.loads((data/'test').read_bytes(),encoding='latin1')
        meta=pickle.loads((data/'meta').read_bytes(),encoding='latin1')
        clean=np.r_[np.asarray(tr['fine_labels'],np.int64),np.asarray(te['fine_labels'],np.int64)]
        raw_images=np.concatenate([tr['data'],te['data']]);names=[n.replace('_',' ') for n in meta['fine_label_names']]
        label_key='noisy_label'
    else:
        data=Path('/home/zfj/dataset/cifar-10-batches-py');human_path=Path('/home/zfj/dataset/cifar-10-100n-main/data/CIFAR-10_human.pt')
        paths=[data/f'data_batch_{i}' for i in range(1,6)]+[data/'test_batch',data/'batches.meta',human_path]
        inp={p.name:sha(p) for p in paths}
        assert inp[human_path.name]=='873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310'
        parts=[pickle.loads(p.read_bytes(),encoding='latin1') for p in paths[:6]]
        clean=np.concatenate([np.asarray(p['labels'],np.int64) for p in parts]);raw_images=np.concatenate([p['data'] for p in parts])
        names=pickle.loads((data/'batches.meta').read_bytes(),encoding='latin1')['label_names']
        label_key='worse_label' # Actual official file key for CIFAR-10N worst labels.
    human=torch.load(human_path,map_location='cpu',weights_only=False)
    assert np.array_equal(clean[:50000],np.asarray(human['clean_label']))
    observed=np.r_[np.asarray(human[label_key],np.int64),clean[50000:]]
    images=raw_images.reshape(-1,3,32,32).transpose(0,2,3,1).copy()
    assert images.shape==(60000,32,32,3) and len(np.unique(clean))==len(names)
    groups=np.array([hashlib.sha256(im.tobytes()).hexdigest() for im in images])
    return images,clean,observed,groups,names,inp

def fixed_split(dataset,clean,observed,groups,names,inp):
    # Official clean classes may define the allowed clean R/E resources. No noisy
    # training target is changed, nor is any training sample selected by correctness.
    test=np.arange(50000,60000,dtype=np.int64)
    test_groups=set(groups[test]);available=np.array([i for i in range(50000) if groups[i] not in test_groups],np.int64)
    by_group={}
    for i in available:by_group.setdefault(str(groups[i]),[]).append(int(i))
    salt=dataset.upper()+'-clean-reference-fixed-20261102';k=len(names)
    ordered=sorted(by_group,key=lambda g:hashlib.sha256((salt+'\0'+g).encode()).hexdigest())
    ref=[];ev=[];used=set()
    for c in range(k):
        # Canonical lowest official index represents each exact-pixel group.
        candidates=[by_group[g][0] for g in ordered if g not in used and clean[by_group[g][0]]==c]
        assert len(candidates)>=66
        chosen=candidates[:16];ref.extend(chosen);used.update(str(groups[i]) for i in chosen)
    for c in range(k):
        candidates=[by_group[g][0] for g in ordered if g not in used and clean[by_group[g][0]]==c]
        assert len(candidates)>=50
        chosen=candidates[:50];ev.extend(chosen);used.update(str(groups[i]) for i in chosen)
    ref=np.array(sorted(ref),np.int64);ev=np.array(sorted(ev),np.int64)
    train=np.array([i for i in available if str(groups[i]) not in used],np.int64)
    ids={'train_ids':train,'reference_ids':ref,'evaluation_ids':ev,'test_ids':test}
    for key,u in ids.items():
        assert len(np.unique(u))==len(u)
        for key2,v in ids.items():
            if key<key2:assert not set(groups[u])&set(groups[v])
    assert np.array_equal(np.bincount(clean[ref],minlength=k),np.full(k,16))
    assert np.array_equal(np.bincount(clean[ev],minlength=k),np.full(k,50))
    allused=set(np.concatenate(list(ids.values())).tolist())
    out=dict(dataset=dataset,selection_salt=salt,source_sha256=inp,prompt_source_sha256=EXPECTED_PROMPT,
             human_label_key='noisy_label' if dataset=='cifar100n' else 'worse_label',
             reference_per_class=16,evaluation_per_class=50,reference_selection_uses_clean_labels=True,
             training_hidden_truth_for_weighting_or_filtering=False,group_rule='SHA256 exact RGB pixels; canonical lowest index for R/E; no near-duplicate claim',
             original_train_n=50000,original_test_n=10000,class_names=names,
             reference_labels=clean[ref].tolist(),evaluation_labels=clean[ev].tolist(),
             excluded_train_ids=sorted(set(range(50000))-allused),
             excluded_matching_test_n=int(sum(groups[i] in test_groups for i in range(50000))),
             train_noise_rate_for_posthoc_report_only=float(np.mean(clean[train]!=observed[train])))
    for key,value in ids.items():out[key]=value.tolist();out[key.replace('_ids','_sha256')]=hashlib.sha256(value.tobytes()).hexdigest()
    return out

def validate_split(lock,clean,observed,groups,names,inp):
    assert lock==fixed_split(lock['dataset'],clean,observed,groups,names,inp),'Locked split differs from deterministic source reconstruction'
    return [np.asarray(lock[key],np.int64) for key in ['train_ids','reference_ids','evaluation_ids','test_ids']]
