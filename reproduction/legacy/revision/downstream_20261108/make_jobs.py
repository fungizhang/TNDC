from common import *
jobs=[]
def add(stage,method,ds,rate,condition,smoke=False):
 domain=ds if ds.startswith('cifar') else 'images'
 # VBL measured peaks: CIFAR10 528MiB; CIFAR100 smoke1500MiB.
 # Keep substantial headroom, and account CUDA context separately in dispatcher.
 cap=(3000 if ds=='cifar100' else 1500) if method=='VBL' and ds.startswith('cifar') else (6500 if domain=='images' else 4000)
 jobs.append(dict(id=f'{method}_{ds}_idn{rate:.1f}_{condition}_s42'+('_smoke' if smoke else ''),stage=stage,method=method,dataset=ds,domain=domain,rate=rate,condition=condition,smoke=smoke,mem=cap))
for stage,method,datasets in [(1,'VBL',['cifar10','cifar100']),(2,'DSS',['OxfordPets','Food101','UCF101']),(3,'FINE',['cifar10','cifar100']),(4,'VBL',['OxfordPets','Food101','UCF101'])]:
 smoke_datasets=datasets if stage in [1,3] else ['Food101']
 for ds in smoke_datasets:
  for c in ['original','tndc']:add(stage,method,ds,.4,c,True)
 for ds in datasets:
  for r in [.4,.6]:
   for c in ['original','tndc']:add(stage,method,ds,r,c)
assert sum(not j['smoke'] for j in jobs)==40
save(HERE/'jobs.json',jobs)
print('40 full runs +',sum(j['smoke'] for j in jobs),'smoke tests')
