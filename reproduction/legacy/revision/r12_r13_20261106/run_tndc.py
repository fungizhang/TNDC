import os,sys,json,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'scripts'))
import experiment_gpu,extension_common
def claim(index,task,min_free,fraction):
 import torch
 assert os.environ.get('R12_R13_MANAGED')=='1'
 torch.set_num_threads(4)
 torch.cuda.set_per_process_memory_fraction(int(os.environ['JOB_MEMORY_MIB'])*1048576/torch.cuda.get_device_properties(0).total_memory)
 return dict(policy='R12 R13 controller, aggregate zfj daytime budget 48000 MiB',gpu=index,budget_mib=int(os.environ['JOB_MEMORY_MIB']))
experiment_gpu.claim=claim
def manifest(name):
 src=Path('/home/zfj/NewEra/ExpResults/NLL_IDN9_20261019')/(name+'_manifest.json')
 d=json.loads(src.read_text());paths=d['paths']
 paths=[p if Path(p).is_file() else p.replace('/mnt/zfj/','/home/zfj/',1) for p in paths]
 assert len(paths)==len(set(paths))==len(d['y'])
 assert all(Path(p).is_file() for p in paths)
 assert min(d['y'])==0 and max(d['y'])==len(d['classes'])-1
 return dict(dataset=name,image_paths=paths,clean_labels=d['y'],class_names=[x.replace('_',' ') for x in d['classes']],original_class_names=d['classes'],split=d['split'],source_manifest=str(src))
extension_common.new_manifest=manifest
# Execution placement only: preserve pixels, dtype, prompt and deterministic decoding.
from transformers import AutoModelForImageTextToText
original_load=AutoModelForImageTextToText.from_pretrained
def bounded_load(*args,**kwargs):
 kwargs['max_memory']={0:'12GiB','cpu':'64GiB'}
 kwargs['offload_buffers']=True
 return original_load(*args,**kwargs)
AutoModelForImageTextToText.from_pretrained=bounded_load
runpy.run_path(str(HERE/'tndc_frozen.py'),run_name='__main__')
