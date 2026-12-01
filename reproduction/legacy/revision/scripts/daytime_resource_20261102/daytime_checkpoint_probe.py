"""Small disposable CUDA state-preservation probe; no scientific training."""
import os, time, json, hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import torch
p = Path(__file__).parent
torch.manual_seed(9182)
x = torch.randn(256, 256, device='cuda', requires_grad=True)
opt = torch.optim.SGD([x], lr=.002, momentum=.9)
(x.square().mean()).backward(); opt.step(); opt.zero_grad()
host = torch.empty(1024, pin_memory=True)
host.fill_(2)
rng = torch.cuda.get_rng_state().clone()
def digest(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()
before = {'x':digest(x), 'momentum':digest(opt.state[x]['momentum_buffer']), 'rng':digest(rng), 'pinned':digest(host)}
(p/'probe_ready.json').write_text(json.dumps({'pid':os.getpid(),'before':before}))
while not (p/'probe_continue').exists(): time.sleep(.2)
after = {'x':digest(x), 'momentum':digest(opt.state[x]['momentum_buffer']), 'rng':digest(torch.cuda.get_rng_state()), 'pinned':digest(host)}
assert before == after, (before, after)
expected = x.detach().clone(); momentum = opt.state[x]['momentum_buffer'].clone()
(x.square().mean()).backward()
momentum.mul_(.9).add_(x.grad)
expected.add_(momentum, alpha=-.002)
opt.step()
torch.cuda.synchronize()
result = {'passed':torch.equal(x.detach(),expected),'before':before,'after':after,'sgd_max_error':float((x.detach()-expected).abs().max()),'pid':os.getpid()}
(p/'probe_result.json').write_text(json.dumps(result))
assert result['passed']
