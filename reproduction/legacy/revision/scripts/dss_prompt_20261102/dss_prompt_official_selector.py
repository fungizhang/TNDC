import os
import torch
import numpy as np
from scipy.stats import norm
from multiprocessing import Pool
import logging
import math
from sklearn.mixture import GaussianMixture
import torch.nn.functional as F


class DSS:
    def __init__(self, args, labels, gt):
        self.args = args
        self.labels = labels.to(args.device)
        self.gt = gt.to(args.device)
        self.device = args.device
        self.n_samples = args.n_samples
        self.num_classes = args.num_classes
        self.n_epoch = args.n_epoch
        self.alpha = args.alpha

        self.probs = torch.zeros(self.n_samples, self.n_epoch, self.num_classes).to(self.device)
        self.score = torch.zeros(self.n_samples, self.num_classes).to(self.device)

        self.current_pred = torch.ones(self.n_samples, self.num_classes).to(self.device) / self.num_classes

        self.MDA = args.MDA
        self.prior_decay = args.prior_decay
        self.marginal_dist = torch.ones(self.num_classes).to(args.device) / self.num_classes

        self.sampled_cnt = torch.zeros(self.n_samples).to(self.device)

    def update(self, index, prob, epoch):
        if self.MDA:
            self.marginal_dist = self.prior_decay * self.marginal_dist + (1 - self.prior_decay) * prob.mean(0)
            prob = prob / (self.num_classes * self.marginal_dist)
            prob = prob / prob.sum(1, keepdim=True)
        
        self.current_pred[index] = prob

        temp = prob.clone()
        self.score[index] += ((temp.unsqueeze(1) > self.probs[index, :epoch]).sum(1) -
                              (temp.unsqueeze(1) < self.probs[index, :epoch]).sum(1)).float()
        
        self.probs[index, epoch] = temp
        
    def select_clean_labels(self, epoch):
        pred = self.current_pred.argmax(1)
        clean_mask = pred.eq(self.labels)
        
        # get z
        n = epoch + 1
        s = self.score
        var_s = (n * (n - 1) * (2 * n + 5)) / 18
        z = (s - s.sign().float()) / math.sqrt(var_s)
        z[s == 0] = 0

        z[torch.arange(self.n_samples), self.labels] = -math.inf

        ignore_mask = z.gt(norm.ppf(1 - self.alpha))

        return clean_mask, ignore_mask
    
    def update2(self, index, prob, epoch):
        if self.MDA:
            self.marginal_dist = self.prior_decay * self.marginal_dist + (1 - self.prior_decay) * prob.mean(0)
            prob = prob / (self.num_classes * self.marginal_dist)
            prob = prob / prob.sum(1, keepdim=True)
        
        self.current_pred[index] = prob

        temp = prob.clone()
        self.score[index] += ((temp.unsqueeze(1) > self.probs[index, :epoch]).sum(1) -
                              (temp.unsqueeze(1) < self.probs[index, :epoch]).sum(1)).float()
        self.score[index] -= (epoch - self.sampled_cnt[index]).unsqueeze(1)
        self.sampled_cnt[index] += 1
        
        self.probs[index, epoch] = prob

    def select_clean_labels2(self, epoch, index):
        pred = self.current_pred[index].argmax(1)
        clean_mask = pred.eq(self.labels[index])

        # get ignore mask
        n = epoch + 1
        s = self.score[index]
        var_s = (n * (n - 1) * (2 * n + 5)) / 18
        z = (s - s.sign().float()) / math.sqrt(var_s)
        z[s == 0] = 0
        z[torch.arange(len(index)), self.labels[index]] = -math.inf

        ignore_mask = z.gt(norm.ppf(1 - self.alpha)).to(self.device)

        return clean_mask, ignore_mask

    def fill_predcition(self, sampled_idx, epoch):
        # get unselected sample idx
        full_idx = torch.arange(self.n_samples)
        unselected_idx = torch.LongTensor(list(set(full_idx.tolist()) - set(sampled_idx.tolist())))

        # use "current prediction" fill the unselected samples' model prediction
        probs = self.current_pred[unselected_idx]
        self.score[unselected_idx] += ((probs.unsqueeze(1) > self.probs[unselected_idx, :epoch]).sum(1) -
                                       (probs.unsqueeze(1) < self.probs[unselected_idx, :epoch]).sum(1)).float()
        self.probs[unselected_idx, epoch] = probs
    

class DIST_CT:
    def __init__(self, args, labels):
        self.args = args
        self.decay = args.decay
        self.device = args.device
        self.n_samples = args.n_samples
        self.num_classes = args.num_classes
        self.n_epoch = args.n_epoch
        self.alpha = args.alpha
        self.labels = labels.to(self.device)

        # CT related
        self.margins = torch.zeros(args.n_samples, args.n_epoch, args.num_classes).to(args.device)
        self.score = torch.zeros(args.n_samples, args.num_classes).to(args.device)

        # DIST related
        self.threshold = torch.ones(args.n_samples).to(args.device) / args.n_samples
        self.pred = torch.ones(args.n_samples, args.num_classes).to(args.device) / args.num_classes

        # MDA related
        self.MDA = args.MDA
        self.prior_decay = args.prior_decay
        self.marginal_dist = torch.ones(self.num_classes).to(args.device) / self.num_classes

        # CCS related
        self.probs = torch.zeros(self.n_samples, self.n_epoch, self.num_classes).to(self.device)
        self.CCS_score = torch.zeros(self.n_samples, self.num_classes).to(self.device)

    def update(self, index, prob, epoch):
        # MDA
        if self.MDA:
            self.marginal_dist = self.prior_decay * self.marginal_dist + (1 - self.prior_decay) * prob.mean(0)
            prob = prob / (self.num_classes * self.marginal_dist)
            prob = prob / prob.sum(1, keepdim=True)

        # update DIST threshold
        self.pred[index] = prob
        self.threshold[index] = (self.decay * self.threshold[index] + (1 - self.decay) * prob.max(1)[0])

        # get current margin
        p = prob[torch.arange(len(index)), self.labels[index]]
        m = (p.view(-1, 1) - prob)

        # update margins
        self.margins[index, epoch] = m

        # update score
        self.score[index] += ((m.unsqueeze(1) > self.margins[index, :epoch]).sum(1) -
                              (m.unsqueeze(1) < self.margins[index, :epoch]).sum(1))
        

        temp = prob.clone()
        self.CCS_score[index] += ((temp.unsqueeze(1) > self.probs[index, :epoch]).sum(1) -
                                  (temp.unsqueeze(1) < self.probs[index, :epoch]).sum(1)).float()
        
        self.probs[index, epoch] = prob

    def select_clean_labels(self, epoch):
        # select correct labels by DIST
        clean_mask = self.pred[torch.arange(self.n_samples), self.labels].gt(self.threshold)

        # add correct labels by CT
        self.score[torch.arange(self.n_samples), self.labels] = 1e6
        s, s_idx = self.score.min(1)

        # get var_s
        n = epoch + 1
        var_s = (n*(n-1)*(2*n+5)) / 18

        # get z
        z = torch.where(s.gt(0), (s - 1) / math.sqrt(var_s), (s + 1) / math.sqrt(var_s))
        z[s == 0] = 0

        # if all the margins are increasing, then this sample may be correctly labeled,
        clean_mask[z.gt(norm.ppf(1 - self.alpha))] = True

        # get ignore mask
        n = epoch + 1
        s = self.CCS_score
        var_s = (n * (n - 1) * (2 * n + 5)) / 18
        z = (s - s.sign().float()) / math.sqrt(var_s)
        z[s == 0] = 0
        z[torch.arange(self.n_samples), self.labels] = -math.inf
        ignore_mask = z.gt(norm.ppf(1 - 0.1)).to(self.device)

        return clean_mask, ignore_mask


class DIST(object):
    def __init__(self, args, labels):
        self.decay = args.decay
        self.device = args.device
        self.n_samples = args.n_samples
        self.num_classes = args.num_classes
        self.n_epoch = args.n_epoch
        self.labels = labels.to(self.device)
        self.threshold = torch.ones(args.n_samples).to(args.device) / args.n_samples
        self.pred = torch.ones(args.n_samples, args.num_classes).to(args.device)
        self.noise_mask = torch.zeros(args.n_samples).bool().to(args.device)
        self.alpha = args.alpha

        self.probs = torch.zeros(self.n_samples, self.n_epoch, self.num_classes).to(self.device)
        self.score = torch.zeros(self.n_samples, self.num_classes).to(self.device)

        self.MDA = args.MDA
        self.marginal_dist = torch.ones(self.num_classes).to(args.device) / self.num_classes
        self.prior_decay = args.prior_decay

    def update(self, index, prob, epoch):
        if self.MDA:
            self.marginal_dist = self.prior_decay * self.marginal_dist + (1 - self.prior_decay) * prob.mean(0)
            prob = prob / (self.num_classes * self.marginal_dist)
            prob = prob / prob.sum(1, keepdim=True)
        self.pred[index] = prob
        self.threshold[index] = (self.decay * self.threshold[index] + (1 - self.decay) * prob.max(1)[0])

        temp = prob.clone()
        self.score[index] += ((temp.unsqueeze(1) > self.probs[index, :epoch]).sum(1) -
                              (temp.unsqueeze(1) < self.probs[index, :epoch]).sum(1)).float()
        
        self.probs[index, epoch] = temp

    def select_clean_labels(self, epoch):
        idx = torch.arange(len(self.labels))
        p = self.pred[idx, self.labels]
        clean_mask = p.gt(self.threshold)

        # get z
        n = epoch + 1
        s = self.score
        var_s = (n * (n - 1) * (2 * n + 5)) / 18
        z = (s - s.sign().float()) / math.sqrt(var_s)
        z[s == 0] = 0

        z[torch.arange(self.n_samples), self.labels] = -math.inf

        ignore_mask = z.gt(norm.ppf(1 - self.alpha))

        return clean_mask, ignore_mask


class GMM(object):
    def __init__(self, args, labels):
        self.args = args
        self.decay = args.decay
        self.device = args.device
        self.n_samples = args.n_samples
        self.num_classes = args.num_classes
        self.n_epoch = args.n_epoch
        self.labels = labels.to(self.device)
        self.pred = torch.ones(args.n_samples, args.num_classes).to(args.device)
        self.noise_mask = torch.zeros(args.n_samples).bool().to(args.device)
        self.reg_covar = args.reg_covar
        self.p_threshold = args.p_threshold

        self.probs = torch.zeros(self.n_samples, self.n_epoch, self.num_classes).to(self.device)
        self.score = torch.zeros(self.n_samples, self.num_classes).to(self.device)

        self.MDA = args.MDA
        self.marginal_dist = torch.ones(self.num_classes).to(args.device) / self.num_classes
        self.prior_decay = args.prior_decay

        self.alpha = args.alpha

    def update(self, index, prob, epoch):
        if self.MDA:
            self.marginal_dist = self.prior_decay * self.marginal_dist + (1 - self.prior_decay) * prob.mean(0)
            prob = prob / (self.num_classes * self.marginal_dist)
            prob = prob / prob.sum(1, keepdim=True)
        self.pred[index] = prob

        temp = prob.clone()
        # add clamp
        if self.args.dataset == 'webvision':
            # temp[temp.gt(0.9)] = 2
            temp[temp.lt(0.1)] = -1

        self.score[index] += ((temp.unsqueeze(1) > self.probs[index, :epoch]).sum(1) -
                            (temp.unsqueeze(1) < self.probs[index, :epoch]).sum(1)).float()
        
        self.probs[index, epoch] = prob

    def select_clean_labels(self, epoch):
        p = self.pred[torch.arange(len(self.labels)), self.labels]
        loss = -torch.log(p + 1e-6).detach().cpu()
        loss = (loss - loss.min()) / (loss.max() - loss.min())
        temp = loss.numpy().reshape(-1, 1)
        gmm = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=self.reg_covar)
        gmm.fit(temp)
        prob = gmm.predict_proba(temp)
        prob = torch.Tensor(prob[:, gmm.means_.argmin()])
        clean_mask = prob.gt(0.5).to(self.device)

        # get ignore mask
        n = epoch + 1
        s = self.score
        var_s = (n * (n - 1) * (2 * n + 5)) / 18
        z = (s - s.sign().float()) / math.sqrt(var_s)
        z[s == 0] = 0
        z[torch.arange(self.n_samples), self.labels] = -math.inf
        ignore_mask = z.gt(norm.ppf(1 - self.alpha)).to(self.device)

        return clean_mask, ignore_mask
