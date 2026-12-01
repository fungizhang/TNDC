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

NUM_CLASSES = {'clothing1m': 14}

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
    parser.add_argument('--data_dir', type=str, default='/data1/data')
    parser.add_argument('--dataset', type=str, default='clothing1m')
    parser.add_argument('--noise_type', type=str, default='real')
    parser.add_argument('--noise_rate', type=float, default=0.4)
    parser.add_argument('--validation_split', type=float, default=None)

    # training config
    parser.add_argument('--experiment_name', type=str, default='dss_plus4c1m_debug')
    parser.add_argument('--alg', type=str, default='DSS+')
    parser.add_argument('--arc', type=str, default='resnet50')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--save_dir', type=str, default='save/debug/')
    parser.add_argument('--n_epoch', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_batches', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.002)
    parser.add_argument('--lr_scheduler', type=str, default='MultiStepLR')
    parser.add_argument('--milestones', type=int, nargs='*', default=[40])
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--min_lr', type=float, default=0.0002)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0005)

    # sample selector config
    parser.add_argument('--warmup_epoch', type=int, default=1)
    parser.add_argument('--m_threshold', type=float, default=0.0)
    parser.add_argument('--MDA', action='store_true', default=False)
    parser.add_argument('--CCS', action='store_true', default=False)
    parser.add_argument('--prior_decay', type=float, default=0.99)
    parser.add_argument('--alpha', type=float, default=0.50)

    # CR config
    parser.add_argument('--mixup_alpha', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=2.0)
    parser.add_argument('--cr_weight', type=float, default=1.0)
    parser.add_argument('--cr_on_all', action='store_true', default=False)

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
        level=logging.INFO,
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
    logits1, logits2, logits_all, labels = [], [], [], []
    for img, label, idx in data:
        img = img.to(args.device)
        out1 = net1(img).cpu()
        out2 = net2(img).cpu()
        logits1.append(out1)
        logits2.append(out2)
        logits_all.append(0.5 * out1 + 0.5 * out2)
        labels.append(label)
    logits1 = torch.cat(logits1, dim=0)
    logits2 = torch.cat(logits2, dim=0)
    logits_all = torch.cat(logits_all, dim=0)
    labels = torch.cat(labels, dim=0)
    acc1, _ = metric(logits1, labels)
    acc2, _ = metric(logits2, labels)
    acc_all, _ = metric(logits_all, labels)
    return acc1, acc2, acc_all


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


def conf_penalty(outputs):
    probs = torch.softmax(outputs, dim=1)
    return torch.mean(torch.sum(probs.log() * probs, dim=1))


def warmup(args, net, optimizer, scaler, warmup_loader):
    net.train()
    log = []
    for (image_w, image_s), label, local_index in tqdm(warmup_loader):
        image = image_s.to(args.device)
        label = label.to(args.device)

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            logit_w = net(image)
            sup_loss = F.cross_entropy(logit_w, label)
            penalty = conf_penalty(logit_w)
            loss = sup_loss + penalty

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        log.append({
            'loss': loss.cpu().item(),
            'sup_loss': sup_loss.cpu().item(),
        })

    for key in log[0]:
        logging.info(f'avg {key}: {sum([_[key] for _ in log]) / len(log)}')


def train(args, net, optimizer, scaler, train_idx, train_loader, clean_mask, ignore_mask, sample_selector):
    net.train()
    log = []
    for (image_w, image_s), label, local_index in tqdm(train_loader):
        image_w = image_w.to(args.device)
        image_s = image_s.to(args.device)
        label = label.to(args.device)
        global_index = train_idx[local_index]
        batch_clean_mask = clean_mask[local_index]
        batch_ignore_mask = ignore_mask[local_index]

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            logit_w = net(image_w)
            pred = logit_w.softmax(-1).detach()

            # sup loss
            if args.CCS:
                logit_w[batch_ignore_mask] = -inf
            sup_loss = F.cross_entropy(logit_w, label, reduction='none')
            sup_loss = torch.where(batch_clean_mask, sup_loss, torch.zeros_like(sup_loss)).mean()

            # Consistency regularization
            target = sample_selector.current_pred[global_index].detach()
            if args.cr_on_all:
                reg = mixup_loss(net, image_s, target, args.mixup_alpha, args.temperature)
            else:
                reg = mixup_loss(net, image_s[batch_clean_mask], target[batch_clean_mask], args.mixup_alpha, args.temperature)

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


@torch.no_grad()
def eval_train(args, net, index, eval_loader, sample_selector):
    net.eval()

    for img, _, local_index in eval_loader:
        img = img.to(args.device)
        prob = net(img).softmax(1)
        global_index = index[local_index]
        sample_selector.update(global_index, prob, args.epoch)

    sample_selector.fill_predcition(index, args.epoch)

    clean_mask, ignore_mask = sample_selector.select_clean_labels2(args.epoch, index)

    return clean_mask, ignore_mask


def eval_sample_selection(clean_true, clean_pred):
    p = precision_score(clean_true, clean_pred) * 100
    r = recall_score(clean_true, clean_pred) * 100
    f1 = f1_score(clean_true, clean_pred) * 100
    logging.info(f'selected clean labels: {clean_pred.sum()}')
    logging.info(f'sample selection result w.r.t clean labels: P: {p:.2f}, R: {r:.2f}, f1: {f1:.2f}')
    return p, r, f1


def save_checkpoint(args, net, name):
    torch.save({
        'net': net.state_dict(),
    }, os.path.join(args.save_dir, name))


def load_checkpoint(args, net, name):
    checkpoint = torch.load(os.path.join(args.save_dir, name))
    net.load_state_dict(checkpoint['net'])


if __name__ == '__main__':
    torch.use_deterministic_algorithms(True, warn_only=True)
    args = init()

    best_valid_acc = 0.0

    # define dataloader, model, optimizer, scheduler
    loader = load_datasets(args)
    valid_loader = loader.run('valid')
    test_loader = loader.run('test')
    logging.info(f'|Valid|: {len(valid_loader.dataset)}, |Test|: {len(test_loader.dataset)}')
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

    for warmup_epoch in range(args.warmup_epoch):
        # warmup net1
        warmup_loader1 = loader.run('sampled', num_batches=args.num_batches)[1]
        warmup(args, net1, optimizer1, scaler, warmup_loader1)

        # warmup net2
        warmup_loader2 = loader.run('sampled', num_batches=args.num_batches)[1]
        warmup(args, net2, optimizer2, scaler, warmup_loader2)

        valid_acc1, valid_acc2, valid_acc_all = test(args, net1, net2, valid_loader)
        logging.info(f'Valid ACC net1: {valid_acc1}, net2: {valid_acc2}, ensemble: {valid_acc_all}')

        test_acc1, test_acc2, test_acc_all = test(args, net1, net2, test_loader)
        logging.info(f'Test ACC net1: {test_acc1}, net2: {test_acc2}, ensemble: {test_acc_all}')

    # training
    for epoch in range(args.n_epoch):
        args.epoch = epoch
        logging.info(f'####### epoch{epoch + 1} #######')
        logging.info(f'learning rate: net1: {scheduler1.get_last_lr()}, net2: {scheduler2.get_last_lr()}')

        # train net1
        train_idx1, train_loader1 = loader.run('sampled', num_batches=args.num_batches)
        eval_loader1 = loader.run('eval_sampled', train_idx=train_idx1)
        clean_mask1, ignore_mask1 = eval_train(args, net2, train_idx1, eval_loader1, sample_selector1)
        logging.info(f'|selected|: {clean_mask1.float().mean() * 100 :.2f}%')
        train(args, net1, optimizer1, scaler, train_idx1, train_loader1, clean_mask1, ignore_mask1, sample_selector1)
        scheduler1.step()

        # train net2
        train_idx2, train_loader2 = loader.run('sampled', num_batches=args.num_batches)
        eval_loader2 = loader.run('eval_sampled', train_idx=train_idx2)
        clean_mask2, ignore_mask2 = eval_train(args, net1, train_idx2, eval_loader2, sample_selector2)
        logging.info(f'|selected|: {clean_mask2.float().mean() * 100 :.2f}%')
        train(args, net2, optimizer2, scaler, train_idx2, train_loader2, clean_mask2, ignore_mask2, sample_selector2)
        scheduler2.step()

        # valid
        if valid_loader is not None:
            valid_acc1, valid_acc2, valid_acc_all = test(args, net1, net2, valid_loader)
            logging.info(f'Valid ACC net1: {valid_acc1}, net2: {valid_acc2}, ensemble: {valid_acc_all}')
            if valid_acc_all > best_valid_acc:
                best_valid_acc = valid_acc_all
                save_checkpoint(args, net1, 'net1.pth')
                save_checkpoint(args, net2, 'net2.pth')

        # test
        test_acc1, test_acc2, test_acc_all = test(args, net1, net2, test_loader)
        logging.info(f'Test ACC net1: {test_acc1}, net2: {test_acc2}, ensemble: {test_acc_all}')

    # test
    if valid_loader is not None:
        load_checkpoint(args, net1, 'net1.pth')
        load_checkpoint(args, net2, 'net2.pth')
        test_acc1, test_acc2, test_acc_all = test(args, net1, net2, test_loader)
        logging.info(f'Test ACC net1: {test_acc1}, net2: {test_acc2}, ensemble: {test_acc_all}')
