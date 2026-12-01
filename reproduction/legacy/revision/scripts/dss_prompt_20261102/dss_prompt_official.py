"""Load only the unmodified official selector class and original CE statements."""
import ast,copy,math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm

def load_official(selector_path,trainer_path):
    selector_path=Path(selector_path);trainer_path=Path(trainer_path)
    tree=ast.parse(selector_path.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DSS')
    ns={'torch':torch,'np':np,'math':math,'norm':norm}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(selector_path),'exec'),ns)
    tree=ast.parse(trainer_path.read_text(encoding='utf-8'))
    trainer=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SampleSelectionTrainer')
    train=next(n for n in trainer.body if isinstance(n,ast.FunctionDef) and n.name=='_train_epoch')
    ctx=next(n for n in ast.walk(train) if isinstance(n,ast.With) and any(isinstance(t.context_expr,ast.Call) and isinstance(t.context_expr.func,ast.Attribute) and t.context_expr.func.attr=='autocast' for t in n.items))
    ccs=next(n for n in ctx.body if isinstance(n,ast.If))
    losses=[n for n in ctx.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='loss' for t in n.targets)]
    assert len(losses)==2
    wrapper=ast.parse('def official_loss(logit,label,clean_idx,ignore_idx):\n logit=logit.clone()\n return None\n').body[0]
    wrapper.body=wrapper.body[:1]+copy.deepcopy(ccs.body)+copy.deepcopy(losses)+[ast.Return(value=ast.Name(id='loss',ctx=ast.Load()))]
    body=ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[]));loss_ns={'torch':torch,'F':F,'inf':math.inf}
    exec(compile(body,str(trainer_path),'exec'),loss_ns)
    return ns['DSS'],loss_ns['official_loss']
