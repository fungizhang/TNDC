"""DSS MDA+CCS rule adapter, not DSS+ and not a relabeling algorithm.

Only observed labels enter the selector. Probability history remains in memory;
it is never an image feature cache and must not be serialized by the runner.
"""
import math
import torch
import torch.nn.functional as F
from scipy.stats import norm

class DSSRules:
    def __init__(self,observed_labels,n_classes,n_epochs=50,alpha=.5,prior_decay=.99,device='cuda'):
        self.labels=observed_labels.to(device=device,dtype=torch.long).clone()
        self.num_classes=int(n_classes);self.n_epochs=int(n_epochs)
        self.alpha=float(alpha);self.prior_decay=float(prior_decay)
        n=len(self.labels)
        self.probs=torch.zeros(n,n_epochs,n_classes,device=device)
        self.score=torch.zeros(n,n_classes,device=device)
        self.current_pred=torch.ones(n,n_classes,device=device)/n_classes
        self.marginal_dist=torch.ones(n_classes,device=device)/n_classes
        self.clean_mask=torch.ones(n,dtype=torch.bool,device=device)
        self.ignore_mask=torch.zeros(n,n_classes,dtype=torch.bool,device=device)
        self.update_count=torch.zeros(n,dtype=torch.int32,device=device)

    @torch.no_grad()
    def update(self,index,prob,epoch_zero_based):
        index=index.to(device=self.labels.device,dtype=torch.long)
        assert prob.shape==(len(index),self.num_classes)
        assert torch.isfinite(prob).all() and (prob>=0).all()
        assert torch.allclose(prob.sum(1),torch.ones(len(prob),device=prob.device),rtol=2e-5,atol=2e-6)
        assert (self.update_count[index]==epoch_zero_based).all(),'Expected one visit per source per epoch'
        self.marginal_dist=self.prior_decay*self.marginal_dist+(1-self.prior_decay)*prob.detach().mean(0)
        aligned=prob.detach()/(self.num_classes*self.marginal_dist)
        aligned=aligned/aligned.sum(1,keepdim=True)
        self.current_pred[index]=aligned
        temp=aligned.clone()
        self.score[index]+=((temp.unsqueeze(1)>self.probs[index,:epoch_zero_based]).sum(1)-(temp.unsqueeze(1)<self.probs[index,:epoch_zero_based]).sum(1)).float()
        self.probs[index,epoch_zero_based]=temp
        self.update_count[index]+=1
        return aligned

    @torch.no_grad()
    def finish_epoch(self,epoch_zero_based,warmup_epochs=3):
        assert (self.update_count==epoch_zero_based+1).all()
        if epoch_zero_based+1<warmup_epochs:
            assert self.clean_mask.all() and not self.ignore_mask.any()
            return self.clean_mask,self.ignore_mask
        n=epoch_zero_based+1;variance=n*(n-1)*(2*n+5)/18
        assert variance>0,'DSS trend requires at least two observations; warmup is fixed at three'
        pred=self.current_pred.argmax(1)
        self.clean_mask=pred.eq(self.labels)
        z=(self.score-self.score.sign().float())/math.sqrt(variance)
        z[self.score==0]=0
        z[torch.arange(len(self.labels),device=self.labels.device),self.labels]=-math.inf
        self.ignore_mask=z.gt(norm.ppf(1-self.alpha))
        assert not self.ignore_mask[torch.arange(len(self.labels),device=self.labels.device),self.labels].any()
        return self.clean_mask,self.ignore_mask

    @torch.no_grad()
    def clone_from(self,source):
        assert self.alpha==source.alpha and self.prior_decay==source.prior_decay
        assert torch.equal(self.labels,source.labels)
        for field in ['probs','score','current_pred','marginal_dist','clean_mask','ignore_mask','update_count']:
            setattr(self,field,getattr(source,field).detach().clone())

def dss_loss(logits,observed,clean_mask,ignore_mask):
    """Official original-batch denominator, old epoch masks, unchanged noisy target."""
    assert clean_mask.shape==(len(logits),) and ignore_mask.shape==logits.shape
    assert not ignore_mask[torch.arange(len(logits),device=logits.device),observed].any()
    masked=logits.masked_fill(ignore_mask,-float('inf'))
    per_source=F.cross_entropy(masked,observed,reduction='none')
    loss=torch.where(clean_mask,per_source,torch.zeros_like(per_source)).mean()
    assert torch.isfinite(loss)
    return loss,per_source
