import csv,json
from pathlib import Path
import numpy as np
def audit(clean,noisy,names):
 k=len(names);matrix=np.zeros((k,k),dtype=np.int64)
 np.add.at(matrix,(noisy,clean),1)
 wrong=matrix.copy();np.fill_diagonal(wrong,-1)
 ndc=np.flatnonzero(matrix.diagonal()<wrong.max(1))
 return dict(samples=len(clean),noise_rate=float(np.mean(clean!=noisy)),ndc_ids=ndc.tolist(),ndc_samples=int(np.isin(noisy,ndc).sum()),transition_counts_observed_by_true=matrix.tolist())
def evaluate(out,clean,noisy,predictions,names,retained=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 report=audit(clean,noisy,names);ndc=np.isin(noisy,report['ndc_ids']);rows=[]
 masks={'all':np.ones(len(clean),bool),'NDC':ndc,'non_NDC':~ndc}
 masks.update({f'class_{c}:{name}':noisy==c for c,name in enumerate(names)})
 for name,pred in predictions.items():
  pred=np.asarray(pred);assert pred.shape==clean.shape
  for group,mask in masks.items():
   n=int(mask.sum());before=(noisy==clean)&mask;after=(pred==clean)&mask;changed=(pred!=noisy)&mask
   row=dict(method=name,group=group,n=n,before_accuracy=float(before.sum()/n) if n else None,after_accuracy=float(after.sum()/n) if n else None,changed=int(changed.sum()),correct_to_wrong=int((before&~after).sum()),wrong_to_correct=int((~before&after).sum()),wrong_to_wrong=int((mask&~before&~after&changed).sum()))
   if retained and name in retained:
    keep=mask&retained[name];row['retained_n']=int(keep.sum());row['retained_accuracy']=float((pred[keep]==clean[keep]).mean()) if keep.any() else None
   rows.append(row)
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with (out/'correction_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 summary=dict(audit=report,groups=[x for x in rows if x['group'] in ['all','NDC','non_NDC']])
 (out/'correction_summary.json').write_text(json.dumps(summary,indent=2))
 return summary
