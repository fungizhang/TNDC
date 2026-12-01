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

CELoss = torch.nn.CrossEntropyLoss()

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
    parser.add_argument('--experiment_name', type=str, default='dss_plus_debug')
    parser.add_argument('--alg', type=str, default='DSS+')
    parser.add_argument('--arc', type=str, default='preact18')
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
    parser.add_argument('--hybrid_pseudo_label', action='store_true', default=False)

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
        logits.append(net1(img).cpu() + net2(img).cpu())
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
    res = F.cross_entropy(net(mixed_img), mixed_target, reduction=reduction)
    return res


def consistency_reg(net, img, target, threshold=0.8):
    mask = target.max(1)[0].gt(threshold)
    reg = F.cross_entropy(net(img), target.argmax(1), reduction='none')
    reg = torch.where(mask, reg, torch.zeros_like(reg)).mean()
    return reg


def warmup(args, net, optimizer, scaler, warmup_loader, sample_selector):
    net.train()
    log = []
    for (image_w, image_s), label, index in tqdm(warmup_loader):
        image_w = image_w.to(args.device)
        image_s = image_s.to(args.device)
        label = label.to(args.device)

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            logit_w = net(image_w)

            # update sample selector
            sample_selector.update(index, logit_w.softmax(-1).detach(), args.epoch)

            # sup loss
            sup_loss = F.cross_entropy(logit_w, label)

            # Consistency regularization
            target = sample_selector.current_pred[index].detach()
            if args.hybrid_pseudo_label:
                reg = mixup_loss(net, image_s, target, args.mixup_alpha, 2.0)
            else:
                reg = mixup_loss(net, image_s, target, args.mixup_alpha, args.temperature)

            loss = sup_loss + args.cr_weight * reg
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        log.append({
            'loss': loss.cpu().item(),
            'sup_loss': sup_loss.cpu().item(),
            'reg': reg.cpu().item() if reg != 0 else 0,
        })
    
    for key in log[0]:
        logging.info(f'avg {key}: {sum([_[key] for _ in log]) / len(log)}')


def train(args, net, optimizer, scaler, train_loader, clean_mask, ignore_mask, sample_selector):
    net.train()
    log = []
    for (image_w, image_s), label, index in tqdm(train_loader):
        image_w = image_w.to(args.device)
        image_s = image_s.to(args.device)
        label = label.to(args.device)
        index = index.to(args.device)
        batch_clean_mask = clean_mask[index]

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            logit_w = net(image_w)

            # update sample selector
            sample_selector.update(index, logit_w.softmax(-1).detach(), args.epoch)

            # sup loss
            if args.CCS:
                logit_w[ignore_mask[index]] = -inf
            sup_loss = F.cross_entropy(logit_w, label, reduction='none')
            sup_loss = torch.where(batch_clean_mask, sup_loss, torch.zeros_like(sup_loss)).mean()

            # Consistency regularization
            target = sample_selector.current_pred[index].detach()
            if args.hybrid_pseudo_label:
                t = torch.ones_like(target)
                t[batch_clean_mask, :] = 2.0
                reg = mixup_loss(net, image_s, target, args.mixup_alpha, 1.0)
            else:
                reg = mixup_loss(net, image_s, target, args.mixup_alpha, args.temperature)
            
            loss = sup_loss + args.cr_weight * reg

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        log.append({
            'loss': loss.cpu().item(),
            'sup_loss': sup_loss.cpu().item(),
            'reg': reg.cpu().item() if reg != 0 else 0,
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
    train_loader = loader.run('train')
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
