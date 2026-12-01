"""Fixed Jo-SRC CIFAR80N-O protocol; offline TNDC scoring, seed 42."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                  WANDB_MODE='offline', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
import argparse, ast, contextlib, hashlib, importlib.util, io, json, pickle, pwd, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path('/home/zfj/projects/paper1/TNDC-main/revision4_20261013')
PROJECT = ROOT.parent
WORK = ROOT / 'results/CIFAR80NO_open_eval_20261102_s42'
HERE = Path(__file__).resolve().parent
MODEL = Path('/home/zfj/models/Qwen2.5-VL-7B-Instruct')

def save(name, value):
    p = WORK / name
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)

def status(stage, **kw):
    save('status.json', dict(stage=stage, time=time.time(), pid=os.getpid(), **kw))
    print(stage, json.dumps(kw, ensure_ascii=False), flush=True)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def load_core():
    spec = importlib.util.spec_from_file_location('tndc_frozen_c80', WORK/'TNDC_core_snapshot.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def args_for(core):
    a = core.build_parser().parse_args([])
    a.dataset_name='cifar80no'; a.noise_mode='sym'; a.noise_ratio=.2; a.seed=42
    a.K=10; a.N=5; a.threshold=.4; a.min_representative_samples=1000
    a.top_ratio=.9; a.min_cluster_size=5; a.cluster_metric='correlation'
    a.open_set_percentile=95.; a.per_class_alpha='none'
    a.mllm_path=str(MODEL); a.save_dir=str(WORK/'tndc'); a.tag='c80no_s42'
    return a

def prepare():
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK/'prepared.json').exists(): return
    status('preparing_inputs')
    source = PROJECT/'TNDC_mod_labels_mllm.py'
    frozen = WORK/'TNDC_core_snapshot.py'
    if frozen.exists(): assert sha(frozen)==sha(source), 'Core changed since partial preparation'
    else: shutil.copy2(source,frozen)
    vendor = HERE/'josrc_noisy_cifar.py'
    tree=ast.parse(vendor.read_text(encoding='utf-8-sig'))
    wanted={'multiclass_noisify','generate_noise_matrix','noisify','noisify_dataset'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    assert len(nodes)==4
    scope={'np':np,'assert_array_almost_equal':np.testing.assert_array_almost_equal}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(vendor),'exec'),scope)
    base=Path('/home/zfj/dataset/cifar-100-python')
    with (base/'train').open('rb') as f: tr=pickle.load(f,encoding='latin1')
    with (base/'meta').open('rb') as f: meta=pickle.load(f,encoding='latin1')
    truth=np.asarray(tr['fine_labels'],dtype=np.int64)
    noisy,rate=scope['noisify_dataset'](100,truth[:,None],'symmetric',.2,.2,42,False)
    noisy=noisy[:,0]
    P=scope['generate_noise_matrix']('symmetric',.2,.2,100)
    assert P.shape==(100,100) and np.all(P[:,80:]==0)
    assert np.allclose(np.diag(P)[:80],.8) and np.allclose(P[80:,:80],1/80)
    assert len(truth)==50000 and (truth>=80).sum()==10000
    assert noisy.min()==0 and noisy.max()==79
    feature_file=PROJECT/'saved_features/cifar100_features_no_aug.pth'
    ck=torch.load(feature_file,map_location='cpu',weights_only=False)
    features=ck['features'].float(); assert np.array_equal(np.asarray(ck['labels']),truth)
    assert features.shape==(50000,1024) and torch.isfinite(features).all()
    paths=[]; image_root=ROOT/'inputs/cifar100n_images'
    image_root.mkdir(exist_ok=True)
    pixels=tr['data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    for i,x in enumerate(pixels):
        p=image_root/f'{i:05d}.png'
        if not p.exists(): Image.fromarray(x).save(p)
        with Image.open(p) as im: assert np.array_equal(np.asarray(im.convert('RGB')),x), str(p)
        paths.append(str(p))
    # The processing manifest intentionally contains no clean labels/OOD identities.
    names=[v.replace('_',' ') for v in meta['fine_label_names']]
    save('processing_manifest.json',dict(image_paths=paths,class_names=names[:80],noisy_labels=noisy.tolist()))
    np.savez_compressed(WORK/'evaluation_truth.npz',true_label=truth,is_ood=truth>=80,
                        is_id_noise=(truth<80)&(truth!=noisy),is_clean=(truth==noisy))
    np.save(WORK/'noise_transition.npy',P)
    protocol=dict(dataset='CIFAR80N-O',seed=42,total_images=50000,inlier_classes=list(range(80)),
      outlier_classes=list(range(80,100)),class_names=names,ood_count=10000,ood_fraction=.2,
      target_inlier_symmetric_noise=.2,realized_inlier_noise=float((noisy[truth<80]!=truth[truth<80]).mean()),
      realized_overall_noise=float(rate),official_source='https://github.com/NUST-Machine-Intelligence-Laboratory/Jo-SRC/blob/main/data/noisy_cifar.py',
      vendor_sha256=sha(vendor),core_sha256=sha(frozen),features=str(feature_file),feature_sha256=sha(feature_file),
      image_alignment='All 50000 RGB PNGs checked against CIFAR100 Python training batch; feature labels match original order.',
      tndc=dict(K=10,N=5,threshold=.4,M=1000,cluster='hdbscan',min_cluster_size=5,metric='correlation',
                top_ratio=.9,open_set_percentile=95,prompt='default',model=str(MODEL)),
      delta='Minimum correlation distance to the 80 TNDC semantic prototypes; higher means more likely OOD.',
      evaluation='OOD positive; Clean and ID noise negative. AUROC, average precision, trapezoidal AUPRC, empirical FPR at first TPR>=.95; precision/recall at unchanged full-pool 95th-percentile threshold. Also 1/2/5/10/15/20/25/30% descriptive sweep, no threshold selection.',
      truth_policy='Clean labels used only for official noise generation, input alignment and evaluation. Passed as None to TNDC clustering and reassignment. No oracle prototypes.',
      scope='One seed, preprocessing/detection only; no downstream classifier training; controlled synthetic open-set benchmark, not natural web noise.')
    save('protocol.json',protocol)
    core=load_core(); a=args_for(core)
    cache_dir=WORK/'clusters';cache_dir.mkdir(exist_ok=True)
    x=features.numpy()
    for c in range(80):
        ids=np.flatnonzero(noisy==c); path=cache_dir/f'{c:02d}.npz'
        if path.exists():
            z=np.load(path);assert np.array_equal(z['indices'],ids);continue
        labels=core._cluster_one_class(x[ids],a)
        np.savez_compressed(path,indices=ids,cluster_labels=labels)
        status('cpu_clustering',completed_classes=c+1,total_classes=80)
    save('prepared.json',dict(time=time.time(),protocol_sha256=sha(WORK/'protocol.json')))
    status('prepared_waiting_gpu')

def gpu_snapshot():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    devices=[dict(index=int(v[0]),uuid=v[1],free_mib=int(v[2]),utilization=int(v[3]))
             for v in ([s.strip() for s in line.split(',')] for line in lines.splitlines())]
    procs=[]
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    for row in lines.splitlines():
        uuid,pid,mem=[s.strip() for s in row.split(',')]; p=Path('/proc')/pid
        try:
            owner=pwd.getpwuid(p.stat().st_uid).pw_name
            cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode() if owner=='zfj' else ''
        except FileNotFoundError: continue
        procs.append(dict(uuid=uuid,pid=int(pid),owner=owner,memory=mem,cmd=cmd))
    return devices,procs

def eligible(g,procs):
    # Nonempty GPU is allowed only with verified zfj revision jobs and sufficient headroom.
    return g['index'] in [1,2,3] and g['free_mib']>=20500 and all(
        p['owner']=='zfj' and str(ROOT/'scripts')+'/' in p['cmd'] for p in procs if p['uuid']==g['uuid'])

def evaluate(delta,noisy,pred,rejected):
    import numpy as np
    from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,roc_curve,auc
    truth=np.load(WORK/'evaluation_truth.npz'); y=truth['is_ood']; assert y.sum()==10000
    assert np.isfinite(delta).all() and delta.shape==(50000,)
    fpr,tpr,thresholds=roc_curve(y,delta,drop_intermediate=False)
    precision,recall,pr_thresholds=precision_recall_curve(y,delta)
    hit=int(np.flatnonzero(tpr>=.95)[0])
    def at_mask(mask):
        tp=int((mask&y).sum());fp=int((mask&~y).sum());fn=int((~mask&y).sum());tn=int((~mask&~y).sum())
        return dict(tp=tp,fp=fp,fn=fn,tn=tn,rejected=int(mask.sum()),precision=tp/max(tp+fp,1),recall=tp/(tp+fn),fpr=fp/(fp+tn))
    sweep=[]
    for ratio in [.01,.02,.05,.10,.15,.20,.25,.30]:
        cutoff=float(np.percentile(delta,100*(1-ratio)));mask=delta>cutoff
        sweep.append(dict(requested_filter_fraction=ratio,cutoff=cutoff,**at_mask(mask)))
    expected=delta>np.percentile(delta,95)
    assert np.array_equal(expected,rejected),'Mismatch between saved delta and actual TNDC rejection mask'
    np.savez_compressed(WORK/'curves.npz',fpr=fpr,tpr=tpr,roc_thresholds=thresholds,precision=precision,recall=recall,pr_thresholds=pr_thresholds)
    np.savez_compressed(WORK/'sample_scores.npz',delta=delta,noisy_label=noisy,corrected_label=pred,rejected=rejected,
                        true_label=truth['true_label'],is_ood=y,is_id_noise=truth['is_id_noise'],is_clean=truth['is_clean'])
    save('filter_sweep.json',sweep)
    groups={}
    for name,key in [('clean','is_clean'),('id_noise','is_id_noise'),('ood','is_ood')]:
        d=delta[truth[key]];groups[name]=dict(n=len(d),mean=float(d.mean()),quantiles=np.quantile(d,[0,.05,.25,.5,.75,.95,1]).tolist())
    result=dict(status='complete',seed=42,positive_class='OOD',n=50000,n_ood=int(y.sum()),
      auroc=float(roc_auc_score(y,delta)),average_precision=float(average_precision_score(y,delta)),
      auprc_trapezoidal=float(auc(recall,precision)),fpr95=float(fpr[hit]),attained_tpr=float(tpr[hit]),
      fpr95_cutoff=float(thresholds[hit]),fixed_filter_5pct=at_mask(rejected),delta_groups=groups,
      metric_notes='FPR95 uses OOD as positive and first empirical TPR>=95%; average precision and trapezoidal PR area are both named explicitly.',
      inlier_label_accuracy_before=float((noisy[~y]==truth['true_label'][~y]).mean()),
      inlier_label_accuracy_after=float((pred[~y]==truth['true_label'][~y]).mean()))
    save('result.json',result);return result

def worker(gpu):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    gpus,procs=gpu_snapshot();g=next(x for x in gpus if x['index']==gpu)
    assert eligible(g,procs),'GPU state changed; worker will not start'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==g['uuid']
    torch.cuda.set_per_process_memory_fraction(.82)
    save('gpu_launch_audit.json',dict(time=time.time(),gpu=g,processes=procs,pid=os.getpid()))
    m=json.loads((WORK/'processing_manifest.json').read_text());noisy=np.array(m['noisy_labels'])
    core=load_core();a=args_for(core);core.set_seed(42);core.COUNT=core.Counters()
    protocol=json.loads((WORK/'protocol.json').read_text())
    assert sha(WORK/'TNDC_core_snapshot.py')==protocol['core_sha256']
    assert sha(HERE/'josrc_noisy_cifar.py')==protocol['vendor_sha256']
    assert sha(protocol['features'])==protocol['feature_sha256']
    ck=torch.load(protocol['features'],map_location='cpu',weights_only=False);features=ck['features'].float();del ck
    call_classes=iter(range(80)); original_cluster=core._cluster_one_class
    def cached_cluster(x,args):
        c=next(call_classes);z=np.load(WORK/'clusters'/f'{c:02d}.npz');ids=np.flatnonzero(noisy==c)
        assert np.array_equal(z['indices'],ids) and np.array_equal(x,features.numpy()[ids])
        return z['cluster_labels']
    core._cluster_one_class=cached_cluster
    status('loading_mllm',gpu=gpu)
    arbiter=core.MLLMArbiter(str(MODEL),max_new_tokens=16,prompt_template='default')
    assert next(arbiter.model.parameters()).device.type=='cuda'
    devices=set(str(v) for v in getattr(arbiter.model,'hf_device_map',{}).values())
    assert not ({'cpu','disk'}&devices),f'Unexpected offload: {devices}'
    raw={};parse=arbiter._parse_yesno
    def parse_record(s):raw['output']=s;return parse(s)
    arbiter._parse_yesno=parse_record
    journal=WORK/'semantic_judgments.jsonl';cache={}
    if journal.exists():
        for line in journal.read_text().splitlines():
            rec=json.loads(line);cache[rec['key']]=rec
    jf=journal.open('a');judge=arbiter.judge;count=0
    class FatalMLLMError(BaseException):pass
    def recorded(image,class_name):
        nonlocal count
        key=hashlib.sha256(image.tobytes()).hexdigest()+'|'+class_name
        count+=1
        if key in cache:return cache[key]['answer']
        raw.clear();buf=io.StringIO()
        with contextlib.redirect_stdout(buf):answer=judge(image,class_name)
        msg=buf.getvalue()
        if '[MLLM ERROR]' in msg:
            save('mllm_error.json',dict(class_name=class_name,message=msg));raise FatalMLLMError(msg)
        rec=dict(key=key,class_name=class_name,answer=bool(answer),raw_output=raw.get('output'),time=time.time())
        jf.write(json.dumps(rec)+'\n');jf.flush();cache[key]=rec
        if count%25==0:status('mllm_arbitration',gpu=gpu,judgments=count,current_class=class_name)
        return bool(answer)
    arbiter.judge=recorded
    # Truth is deliberately absent from both TNDC calls.
    stats,checked,reps=core.hdbscan_cluster_analysis(features,torch.from_numpy(noisy),None,m['class_names'],m['image_paths'],arbiter,a,np.random.default_rng(42))
    jf.close();save('representatives.json',reps);save('cluster_stats.json',stats);save('checked.json',checked)
    del arbiter.model;torch.cuda.empty_cache()
    feats=features.cuda();ys=torch.from_numpy(noisy).cuda()
    metrics,pred,rejected=core.reassign_labels_by_centroid(feats,ys,None,reps,a,torch.device('cuda:0'))
    x=features.numpy();cent=np.stack([x[reps[c]].mean(0) for c in range(80)])
    ft=features.cuda();ct=torch.from_numpy(cent).float().cuda()
    fn=torch.nn.functional.normalize(ft-ft.mean(1,keepdim=True),p=2,dim=1)
    cn=torch.nn.functional.normalize(ct-ct.mean(1,keepdim=True),p=2,dim=1)
    delta=(1-torch.mm(fn,cn.T)).min(1).values.cpu().numpy()
    # Core preserves insertion order of classes. Check numerical agreement of masks.
    result=evaluate(delta,noisy,np.asarray(pred),np.asarray(rejected,dtype=bool))
    save('core_metrics.json',metrics)
    status('complete',result=result)

def queue():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    prepare()
    if (WORK/'result.json').exists():return
    while True:
        gpus,procs=gpu_snapshot()
        candidates=[g for g in gpus if eligible(g,procs)]
        if candidates:
            g=max(candidates,key=lambda x:x['free_mib'])
            status('launching_mllm',gpu=g['index'],free_mib=g['free_mib'])
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=g['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID')
            code=subprocess.call([sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--gpu',str(g['index'])],env=env)
            if code:status('failed',worker_exit_code=code)
            return
        status('waiting_gpu_memory',required_free_mib=20500,allowed_gpu=[1,2,3],
               gpu_snapshot=[g for g in gpus if g['index'] in [1,2,3]],
               reason='Verified ownership and >=20500 MiB free required; existing jobs untouched.')
        time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--gpu',type=int);a=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if a.worker: worker(a.gpu)
    else:
        import fcntl
        lock=(WORK/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save('queue_pid.json',dict(pid=os.getpid(),time=time.time()))
        try:queue()
        except BaseException as e:
            status('failed',error=repr(e));raise
