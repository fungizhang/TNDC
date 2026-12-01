import os
import json
import random
import argparse
import datetime
import logging
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from dataloader.dataloaders import *
from model.model import get_model
from tqdm import tqdm
from torch.cuda.amp import GradScaler
from model.SampleSelector import DSS
from math import inf

NUM_CLASSES = {'cifar-10': 10, 'cifar-100': 100, 'cifar-10n': 10, 'cifar-100n': 100, 'clothing1m': 14, 'webvision': 50}


class SupConLoss(torch.nn.Module):

    def __init__(self, temperature=0.05, contrast_mode='all',
                 base_temperature=0.05):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        anchor_dot_contrast[anchor_dot_contrast==float('inf')] = 1

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        logits[logits==float('inf')] = 1


        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        mask[mask==float('inf')] = 1

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        log_prob[log_prob==float('inf')] = 1

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss
    
contrastive_criterion = SupConLoss()


def init():
    args = get_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(args.seed)
    save_dir = os.path.join(args.save_dir, args.experiment_name, datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    args.save_dir = save_dir
    args.num_classes = NUM_CLASSES[args.dataset]
    set_logger(args)
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        f.write(json.dumps(vars(args), indent=4))
    return args


def get_args():
    parser = argparse.ArgumentParser()
    # dataset config
    parser.add_argument('--data_dir', type=str, default='path_to_data')
    parser.add_argument('--dataset', type=str, default='cifar-100')
    parser.add_argument('--noise_type', type=str, default='noisy')
    parser.add_argument('--noise_rate', type=float, default=0.4)
    parser.add_argument('--validation_split', type=float, default=None)

    # training config
    parser.add_argument('--experiment_name', type=str, default='dss_plus_with_fc_debug')
    parser.add_argument('--alg', type=str, default='DSS+')
    parser.add_argument('--arc', type=str, default='preact18fc')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--save_dir', type=str, default='save/debug/')
    parser.add_argument('--n_epoch', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--lr_scheduler', type=str, default='CosineAnnealingLR')
    parser.add_argument('--milestones', type=int, nargs='*', default=[10, 20])
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--min_lr', type=float, default=0.0002)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0005)

    # sample selector config
    parser.add_argument('--warmup_epoch', type=int, default=1)
    parser.add_argument('--MDA', action='store_true', default=False)
    parser.add_argument('--CCS', action='store_true', default=False)
    parser.add_argument('--prior_decay', type=float, default=0.99)
    parser.add_argument('--alpha', type=float, default=0.10)

    # CR config
    parser.add_argument('--mixup_alpha', type=float, default=1.0)
    parser.add_argument('--temperature', type=float, default=2.0)
    parser.add_argument('--cr_weight', type=float, default=1.0)
    parser.add_argument('--cr_with_linear_warmup', action='store_true', default=False)

    # feature consistency config
    parser.add_argument('--fc_weight', type=float, default=0.025)

    # Debug output
    parser.add_argument('--debug', action='store_true', default=False)

    args = parser.parse_args()
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True
    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def set_logger(args):
    log_file = os.path.join(args.save_dir, 'log.txt')
    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.DEBUG,
        datefmt='%Y-%m%d %H:%M:%S',
        filename=log_file,
        filemode='w',
    )

    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)



@torch.no_grad()
def test(args, net1, net2, data):
    net1.eval()
    net2.eval()
    logits, labels = [], []
    for img, label, idx in data:
        img = img.to(args.device)
        logits.append(net1(img)[1].cpu() + net2(img)[1].cpu())
        labels.append(label)
    logits = torch.cat(logits, dim=0)
    labels = torch.cat(labels, dim=0)
    acc, top5 = metric(logits, labels)
    return acc, top5


def metric(logit, target, topk=(1, 5)):
    _, pred = logit.topk(max(topk), dim=1, largest=True, sorted=True)
    correct = pred.eq(target.reshape(-1, 1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:, :k].float().sum()
        res.append(100 * correct_k / target.size(0))
    return res


def mixup_loss(net, img, target, alpha, t, reduction="mean"):
    n = len(img)
    if n == 0:
        return 0

    # sharpen
    target = torch.pow(target, t)
    target = target / target.sum(1, keepdim=True)
    target = target.detach()

    l = np.random.beta(alpha, alpha)
    l = max(l, 1 - l)
    temp = torch.randperm(n)
    img_a, img_b = img, img[temp]
    target_a, target_b = target, target[temp]
    mixed_img = l * img_a + (1 - l) * img_b
    mixed_target = l * target_a + (1 - l) * target_b
    res = F.cross_entropy(net(mixed_img)[1], mixed_target, reduction=reduction)
    return res


def consistency_reg(net, img, target, threshold=0.8):
    mask = target.max(1)[0].gt(threshold)
    reg = F.cross_entropy(net(img), target.argmax(1), reduction='none')
    reg = torch.where(mask, reg, torch.zeros_like(reg)).mean()
    return reg


def warmup(args, net, optimizer, scaler, warmup_loader, sample_selector):
    net.train()
    log = []
    for (image_w, image_s1, image_s2), label, index in tqdm(warmup_loader):
        image_w = image_w.to(args.device)
        image_s1 = image_s1.to(args.device)
        image_s2 = image_s2.to(args.device)
        label = label.to(args.device)

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            f_w, logit_w = net(image_w)

            # update sample selector
            sample_selector.update(index, logit_w.softmax(-1).detach(), args.epoch)

            # sup loss
            sup_loss = F.cross_entropy(logit_w, label)

            # Consistency regularization
            target = sample_selector.current_pred[index].detach()
            reg = mixup_loss(net, image_s1, target, args.mixup_alpha, args.temperature)

            # penalty
            prior = torch.ones(args.num_classes) / args.num_classes
            prior = prior.cuda()
            pred_mean = torch.softmax(logit_w, dim=1).mean(0)
            penalty = torch.sum(prior * torch.log(prior / pred_mean))

            # feature consistency loss
            f_s1, _ = net(image_s1)
            f_s2, _ = net(image_s2)
            f_s1 = F.normalize(f_s1, dim=1)
            f_s2 = F.normalize(f_s2, dim=1)
            features = torch.cat([f_s1.unsqueeze(1), f_s2.unsqueeze(1)], dim=1)
            loss_simCLR = contrastive_criterion(features)

            if args.cr_with_linear_warmup:
                cr_weight = args.cr_weight * args.epoch / args.warmup_epoch
                loss = sup_loss + cr_weight * reg + args.fc_weight * loss_simCLR + penalty
            else:
                loss = sup_loss + args.cr_weight * reg + args.fc_weight * loss_simCLR + penalty
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        log.append({
            'loss': loss.cpu().item(),
            'sup_loss': sup_loss.cpu().item(),
            'reg': reg.cpu().item() if reg != 0 else 0,
            'loss_simCLR': loss_simCLR.cpu().item(),
            'penalty': penalty.cpu().item()
        })
    
    for key in log[0]:
        logging.info(f'avg {key}: {sum([_[key] for _ in log]) / len(log)}')


def train(args, net, optimizer, scaler, train_loader, clean_mask, ignore_mask, sample_selector):
    net.train()
    log = []
    for (image_w, image_s1, image_s2), label, index in tqdm(train_loader):
        image_w = image_w.to(args.device)
        image_s1 = image_s1.to(args.device)
        image_s2 = image_s2.to(args.device)
        label = label.to(args.device)
        index = index.to(args.device)
        batch_clean_mask = clean_mask[index]

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            _, logit_w = net(image_w)

            # update sample selector
            sample_selector.update(index, logit_w.softmax(-1).detach(), args.epoch)

            # sup loss
            if args.CCS:
                logit_w[ignore_mask[index]] = -inf
            sup_loss = F.cross_entropy(logit_w, label, reduction='none')
            sup_loss = torch.where(batch_clean_mask, sup_loss, torch.zeros_like(sup_loss)).mean()

            # Consistency regularization
            target = sample_selector.current_pred[index].detach()
            reg = mixup_loss(net, image_s1, target, args.mixup_alpha, args.temperature)

            # penalty
            prior = torch.ones(args.num_classes) / args.num_classes
            prior = prior.cuda()
            pred_mean = torch.softmax(logit_w, dim=1).mean(0)
            penalty = torch.sum(prior * torch.log(prior / pred_mean))

            # feature consistency loss
            f_s1, _ = net(image_s1)
            f_s2, _ = net(image_s2)
            f_s1 = F.normalize(f_s1, dim=1)
            f_s2 = F.normalize(f_s2, dim=1)
            features = torch.cat([f_s1.unsqueeze(1), f_s2.unsqueeze(1)], dim=1)
            loss_simCLR = contrastive_criterion(features)
            
            loss = sup_loss + args.cr_weight * reg + args.fc_weight * loss_simCLR + penalty

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        log.append({
            'loss': loss.cpu().item(),
            'sup_loss': sup_loss.cpu().item(),
            'reg': reg.cpu().item() if reg != 0 else 0,
            'loss_simCLR': loss_simCLR.cpu().item(),
            'penalty': penalty.cpu().item()
        })
    
    for key in log[0]:
        logging.info(f'avg {key}: {sum([_[key] for _ in log]) / len(log)}')


def eval_sample_selection(clean_true, clean_pred):
    p = precision_score(clean_true, clean_pred) * 100
    r = recall_score(clean_true, clean_pred) * 100
    f1 = f1_score(clean_true, clean_pred) * 100
    logging.info(f'selected clean labels: {clean_pred.sum()}')
    logging.info(f'sample selection result w.r.t clean labels: P: {p:.2f}, R: {r:.2f}, f1: {f1:.2f}')
    return p, r, f1


def save_checkpoint(args, net1, net2, name):
    torch.save({
        'net1': net1.state_dict(),
        'net2': net2.state_dict()
    }, os.path.join(args.save_dir, name))


def load_checkpoint(args, net1, net2, name):
    checkpoint = torch.load(os.path.join(args.save_dir, name))
    net1.load_state_dict(checkpoint['net1'])
    net2.load_state_dict(checkpoint['net2'])


if __name__ == '__main__':
    torch.use_deterministic_algorithms(True, warn_only=False)
    args = init()

    valid_top1_log, valid_top5_log = [], []
    test_top1_log, test_top5_log = [], []
    best_valid_top1, best_test_top1 = 0.0, 0.0

    # define dataloader, model, optimizer, scheduler
    loader = load_datasets(args)
    args.clean_true = loader.train_noisy_labels == loader.train_gt_labels
    args.noisy_labels = torch.LongTensor(loader.train_noisy_labels).to(args.device)
    args.gt_labels = torch.LongTensor(loader.train_gt_labels).to(args.device)
    torch.save(loader.train_noisy_labels, os.path.join(args.save_dir, 'noisy_label.pth'))
    torch.save(loader.train_gt_labels, os.path.join(args.save_dir, 'clean_label.pth'))
    args.n_samples = len(loader.train_noisy_labels)
    net1 = get_model(args).to(args.device)
    net2 = get_model(args).to(args.device)
    optimizer1 = torch.optim.SGD(params=filter(lambda p: p.requires_grad, net1.parameters()),
                                 lr=args.lr,
                                 momentum=args.momentum,
                                 weight_decay=args.weight_decay)    
    optimizer2 = torch.optim.SGD(params=filter(lambda p: p.requires_grad, net2.parameters()),
                                 lr=args.lr,
                                 momentum=args.momentum,
                                 weight_decay=args.weight_decay)
    scaler = GradScaler()
    if args.lr_scheduler == 'MultiStepLR':
        scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer1, milestones=args.milestones, gamma=args.gamma)
        scheduler2 = torch.optim.lr_scheduler.MultiStepLR(optimizer2, milestones=args.milestones, gamma=args.gamma)
    elif args.lr_scheduler == 'CosineAnnealingLR':
        scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=args.n_epoch, eta_min=args.min_lr)
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=args.n_epoch, eta_min=args.min_lr)
    else:
        raise ValueError(f'LR scheduler {args.lr_scheduler} is not supported!')

    # define sample selector
    sample_selector1 = DSS(args, args.noisy_labels, args.gt_labels)
    sample_selector2 = DSS(args, args.noisy_labels, args.gt_labels)

    # training
    train_loader = loader.run('train_with_fc')
    valid_loader = loader.run('valid')
    test_loader = loader.run('test')
    for epoch in range(args.n_epoch):
        args.epoch = epoch
        logging.info(f'####### epoch{epoch + 1} #######')
        logging.info(f'learning rate: net1: {scheduler1.get_last_lr()}, net2: {scheduler2.get_last_lr()}')

        # warmup
        if epoch < args.warmup_epoch:
            logging.info('Sample selection by net1:')
            clean_mask1, ignore_mask1 = sample_selector1.select_clean_labels(epoch-1)
            eval_sample_selection(args.clean_true, clean_mask1.cpu().numpy())

            logging.info('Sample selection by net2:')
            clean_mask2, ignore_mask2 = sample_selector2.select_clean_labels(epoch-1)
            eval_sample_selection(args.clean_true, clean_mask2.cpu().numpy())

            logging.info('Sample selection by both network:')
            both_selected = clean_mask1 & clean_mask2
            eval_sample_selection(args.clean_true, both_selected.cpu().numpy())
            
            # warmup net1
            warmup(args, net1, optimizer1, scaler, train_loader, sample_selector1)
            scheduler1.step()

            # warmup net2
            warmup(args, net2, optimizer2, scaler, train_loader, sample_selector2)
            scheduler2.step()
        else:
            # update clean mask
            logging.info('Sample selection by net1:')
            clean_mask1, ignore_mask1 = sample_selector1.select_clean_labels(epoch-1)
            eval_sample_selection(args.clean_true, clean_mask1.cpu().numpy())

            logging.info('Sample selection by net2:')
            clean_mask2, ignore_mask2 = sample_selector2.select_clean_labels(epoch-1)
            eval_sample_selection(args.clean_true, clean_mask2.cpu().numpy())

            logging.info('Sample selection by both network:')
            both_selected = clean_mask1 & clean_mask2
            eval_sample_selection(args.clean_true, both_selected.cpu().numpy())

            # Train net1
            train(args, net1, optimizer1, scaler, train_loader, clean_mask2, ignore_mask2, sample_selector1)
            scheduler1.step()

            # Train net2
            train(args, net2, optimizer2, scaler, train_loader, clean_mask1, ignore_mask1, sample_selector2)
            scheduler2.step()

        # valid
        if valid_loader is not None:
            valid_top1, valid_top5 = test(args, net1, net2, valid_loader)
            logging.info(f'Valid top1: {valid_top1}, top5: {valid_top5}')
            if valid_top1 > best_valid_top1:
                best_valid_top1 = valid_top1
                save_checkpoint(args, net1, net2, 'best_valid.pth')
                logging.info(f'New best valid top1, save checkpoint to {os.path.join(args.save_dir, "best_valid.pth")}')
            valid_top1_log.append(valid_top1)
            valid_top5_log.append(valid_top5)
            logging.info(f'Avg valid top1: {sum(valid_top1_log[-10:])/len(valid_top1_log[-10:])}, '
                         f'Avg valid top5: {sum(valid_top5_log[-10:])/len(valid_top5_log[-10:])}')
        
        # test
        test_top1, test_top5 = test(args, net1, net2, test_loader)
        logging.info(f'test top1: {test_top1}, top5: {test_top5}')
        if test_top1 > best_test_top1:
                best_test_top1 = test_top1
                save_checkpoint(args, net1, net2, 'best_test.pth')
                logging.info(f'New best test top1, save checkpoint to {os.path.join(args.save_dir, "best_test.pth")}')
        test_top1_log.append(test_top1)
        test_top5_log.append(test_top5)
        logging.info(f'Avg test top1: {sum(test_top1_log[-10:]) / len(test_top1_log[-10:])}, '
                     f'Avg test top5: {sum(test_top5_log[-10:]) / len(test_top5_log[-10:])}')
        save_checkpoint(args, net1, net2, 'last.pth')

    # test
    if valid_loader is not None:
        logging.info(f'Load checkpoint from {os.path.join(args.save_dir, "best_valid.pth")}...')
        load_checkpoint(args, net1, net2, 'best_valid.pth')
        valid_top1, valid_top5 = test(args, net1, net2, valid_loader)
        logging.info(f'Valid top1: {valid_top1}, top5: {valid_top5}')
        test_top1, test_top5 = test(args, net1, net2, test_loader)
        logging.info(f'Test top1: {test_top1}, top5: {test_top5}')
