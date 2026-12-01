"""Run on the server CPU before any CIFAR GPU preflight; never overwrites a lock."""
from pathlib import Path
import json,argparse
from cifar_data import load_data,fixed_split,sha
parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['cifar100n','cifar10n'],required=True);args=parser.parse_args()
data=load_data(args.dataset);lock=fixed_split(args.dataset,*data[1:]);path=Path(__file__).with_name(args.dataset+'.split.json')
text=json.dumps(lock,indent=2,ensure_ascii=False)+'\n'
if path.exists():assert path.read_text()==text,'Refuse to replace existing split lock'
else:path.write_text(text)
summary={k:lock[k] for k in ['dataset','source_sha256','prompt_source_sha256','excluded_matching_test_n','train_noise_rate_for_posthoc_report_only']}
summary.update(split_sha256=sha(path),counts={key:len(lock[key]) for key in ['train_ids','reference_ids','evaluation_ids','test_ids','excluded_train_ids']},per_class={'R':16,'E':50},gpu_used=False)
Path(__file__).with_name(args.dataset+'_split_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
