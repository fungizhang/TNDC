"""
Train DivideMix on mini-WebVision, optionally with TNDC-corrected labels.

This is a drop-in replacement for `Train_webvision.py` with three additions:
  1.  --label_path:  inject TNDC-corrected labels (a JSON list of int, length
                     equals the number of training samples after num_class
                     filtering). When None, identical to vanilla DivideMix.
  2.  --seed:        full seeding of random / numpy / torch / cuda / cudnn.
  3.  --exp_name:    output prefix for checkpoints and logs, so that
                     vanilla and TNDC runs can coexist without collision.

Usage (vanilla DivideMix, single seed):
    python Train_webvision_tndc.py \
        --data_path /mnt/zfj/dataset/others/ \
        --gpuid 0 --seed 42 \
        --exp_name webvision_dividemix_seed42

Usage (DivideMix + TNDC, same data):
    python Train_webvision_tndc.py \
        --data_path /mnt/zfj/dataset/others/ \
        --gpuid 0 --seed 42 \
        --label_path ./tndc_outputs/dino_mod_labels_webvision_mini_real_0.0_seed42_main.json \
        --exp_name webvision_dividemix_tndc_seed42
"""

from __future__ import print_function

import argparse
import os
import random
import sys

import numpy as np
import torch

import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.mixture import GaussianMixture

import torchnet
from InceptionResNetV2 import *

# Use the TNDC-aware dataloader. Falls back to vanilla behaviour when
# --label_path is not given.
import dataloader_webvision_tndc as dataloader


# ============================================================================
# Args
# ============================================================================
parser = argparse.ArgumentParser(description='DivideMix on WebVision (+ TNDC)')
parser.add_argument('--batch_size', default=32, type=int)
parser.add_argument('--lr', '--learning_rate', default=0.01, type=float)
parser.add_argument('--alpha', default=0.5, type=float, help='Beta param for MixMatch')
parser.add_argument('--lambda_u', default=0, type=float, help='unsup loss weight')
parser.add_argument('--p_threshold', default=0.5, type=float, help='clean prob threshold')
parser.add_argument('--T', default=0.5, type=float, help='sharpening temp')
parser.add_argument('--num_epochs', default=80, type=int)
parser.add_argument('--num_class', default=50, type=int)
parser.add_argument('--data_path', default='/mnt/zfj/dataset/others/', type=str,
                    help='WebVision root directory '
                         '(must contain info/, google/, val_images_256/...).')
parser.add_argument('--gpuid', default=0, type=int)

# --- TNDC additions ----------------------------------------------------------
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--exp_name', default='webvision_dividemix', type=str,
                    help='Prefix for checkpoint and log filenames.')
parser.add_argument('--label_path', type=str, default=None,
                    help='Path to TNDC-corrected labels JSON. '
                         'If None, run vanilla DivideMix on raw noisy labels.')
parser.add_argument('--ckpt_dir', default='./checkpoint', type=str)
args = parser.parse_args()


# ============================================================================
# Seeding (numpy + cudnn deterministic added; original only set torch/random)
# ============================================================================
torch.cuda.set_device(args.gpuid)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
cudnn.deterministic = True
cudnn.benchmark = False


# ============================================================================
# Logging
# ============================================================================
os.makedirs(args.ckpt_dir, exist_ok=True)
stats_log = open(os.path.join(args.ckpt_dir, f'{args.exp_name}_stats.txt'), 'w')
test_log  = open(os.path.join(args.ckpt_dir, f'{args.exp_name}_acc.txt'),   'w')
print(f'[exp] {args.exp_name}  |  seed={args.seed}  |  '
      f'TNDC={"ON" if args.label_path else "OFF"}')
if args.label_path:
    print(f'[exp] TNDC labels: {args.label_path}')


# ============================================================================
# Train / warmup / test / eval_train  (identical to original Train_webvision.py)
# ============================================================================
def train(epoch, net, net2, optimizer, labeled_trainloader, unlabeled_trainloader):
    net.train()
    net2.eval()
    unlabeled_train_iter = iter(unlabeled_trainloader)
    num_iter = (len(labeled_trainloader.dataset) // args.batch_size) + 1

    for batch_idx, (inputs_x, inputs_x2, labels_x, w_x) in enumerate(labeled_trainloader):
        try:
            inputs_u, inputs_u2 = next(unlabeled_train_iter)
        except StopIteration:
            unlabeled_train_iter = iter(unlabeled_trainloader)
            inputs_u, inputs_u2 = next(unlabeled_train_iter)
        batch_size = inputs_x.size(0)

        labels_x = torch.zeros(batch_size, args.num_class).scatter_(1, labels_x.view(-1, 1), 1)
        w_x = w_x.view(-1, 1).type(torch.FloatTensor)

        inputs_x, inputs_x2, labels_x, w_x = (
            inputs_x.cuda(), inputs_x2.cuda(), labels_x.cuda(), w_x.cuda()
        )
        inputs_u, inputs_u2 = inputs_u.cuda(), inputs_u2.cuda()

        with torch.no_grad():
            outputs_u11 = net(inputs_u)
            outputs_u12 = net(inputs_u2)
            outputs_u21 = net2(inputs_u)
            outputs_u22 = net2(inputs_u2)
            pu = (
                torch.softmax(outputs_u11, dim=1)
                + torch.softmax(outputs_u12, dim=1)
                + torch.softmax(outputs_u21, dim=1)
                + torch.softmax(outputs_u22, dim=1)
            ) / 4
            ptu = pu ** (1 / args.T)
            targets_u = (ptu / ptu.sum(dim=1, keepdim=True)).detach()

            outputs_x  = net(inputs_x)
            outputs_x2 = net(inputs_x2)
            px = (torch.softmax(outputs_x, dim=1) + torch.softmax(outputs_x2, dim=1)) / 2
            px = w_x * labels_x + (1 - w_x) * px
            ptx = px ** (1 / args.T)
            targets_x = (ptx / ptx.sum(dim=1, keepdim=True)).detach()

        l = np.random.beta(args.alpha, args.alpha)
        l = max(l, 1 - l)

        all_inputs  = torch.cat([inputs_x, inputs_x2, inputs_u, inputs_u2], dim=0)
        all_targets = torch.cat([targets_x, targets_x, targets_u, targets_u], dim=0)
        idx = torch.randperm(all_inputs.size(0))
        input_a, input_b   = all_inputs,  all_inputs[idx]
        target_a, target_b = all_targets, all_targets[idx]

        mixed_input  = l * input_a[:batch_size * 2] + (1 - l) * input_b[:batch_size * 2]
        mixed_target = l * target_a[:batch_size * 2] + (1 - l) * target_b[:batch_size * 2]

        logits = net(mixed_input)
        Lx = -torch.mean(torch.sum(F.log_softmax(logits, dim=1) * mixed_target, dim=1))

        prior = (torch.ones(args.num_class) / args.num_class).cuda()
        pred_mean = torch.softmax(logits, dim=1).mean(0)
        penalty = torch.sum(prior * torch.log(prior / pred_mean))

        loss = Lx + penalty
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sys.stdout.write('\r')
        sys.stdout.write(
            '%s | Epoch [%3d/%3d] Iter[%4d/%4d]\t Labeled loss: %.2f'
            % (args.exp_name, epoch, args.num_epochs, batch_idx + 1, num_iter, Lx.item())
        )
        sys.stdout.flush()


def warmup(epoch, net, optimizer, dataloader_):
    net.train()
    num_iter = (len(dataloader_.dataset) // dataloader_.batch_size) + 1
    for batch_idx, (inputs, labels, path) in enumerate(dataloader_):
        inputs, labels = inputs.cuda(), labels.cuda()
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = CEloss(outputs, labels)
        loss.backward()
        optimizer.step()
        sys.stdout.write('\r')
        sys.stdout.write(
            '%s | Epoch [%3d/%3d] Iter[%4d/%4d]\t CE-loss: %.4f'
            % (args.exp_name, epoch, args.num_epochs, batch_idx + 1, num_iter, loss.item())
        )
        sys.stdout.flush()


def test(epoch, net1, net2, test_loader):
    acc_meter.reset()
    net1.eval()
    net2.eval()
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = net1(inputs) + net2(inputs)
            acc_meter.add(outputs, targets)
    return acc_meter.value()


def eval_train(model, all_loss):
    model.eval()
    num_iter = (len(eval_loader.dataset) // eval_loader.batch_size) + 1
    losses = torch.zeros(len(eval_loader.dataset))
    with torch.no_grad():
        for batch_idx, (inputs, targets, index) in enumerate(eval_loader):
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)
            loss = CE(outputs, targets)
            for b in range(inputs.size(0)):
                losses[index[b]] = loss[b]
            sys.stdout.write('\r')
            sys.stdout.write('| Evaluating loss Iter[%3d/%3d]\t' % (batch_idx, num_iter))
            sys.stdout.flush()

    losses = (losses - losses.min()) / (losses.max() - losses.min())
    all_loss.append(losses)

    input_loss = losses.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)
    gmm.fit(input_loss)
    prob = gmm.predict_proba(input_loss)
    prob = prob[:, gmm.means_.argmin()]
    return prob, all_loss


def linear_rampup(current, warm_up, rampup_length=16):
    current = np.clip((current - warm_up) / rampup_length, 0.0, 1.0)
    return args.lambda_u * float(current)


class SemiLoss:
    def __call__(self, outputs_x, targets_x, outputs_u, targets_u, epoch, warm_up):
        probs_u = torch.softmax(outputs_u, dim=1)
        Lx = -torch.mean(torch.sum(F.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((probs_u - targets_u) ** 2)
        return Lx, Lu, linear_rampup(epoch, warm_up)


class NegEntropy:
    def __call__(self, outputs):
        probs = torch.softmax(outputs, dim=1)
        return torch.mean(torch.sum(probs.log() * probs, dim=1))


def create_model():
    return InceptionResNetV2(num_classes=args.num_class).cuda()


# ============================================================================
# Main
# ============================================================================
warm_up = 1

loader = dataloader.webvision_dataloader(
    batch_size=args.batch_size,
    num_class=args.num_class,
    num_workers=2,
    root_dir=args.data_path,
    log=stats_log,
    tndc_label_path=args.label_path,   # <-- TNDC injection point
)

print('| Building net')
net1 = create_model()
net2 = create_model()
cudnn.benchmark = True   # safe to re-enable AFTER seeding (matches original)

criterion = SemiLoss()
optimizer1 = optim.SGD(net1.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
optimizer2 = optim.SGD(net2.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

CE     = nn.CrossEntropyLoss(reduction='none')
CEloss = nn.CrossEntropyLoss()
conf_penalty = NegEntropy()

all_loss = [[], []]
acc_meter = torchnet.meter.ClassErrorMeter(topk=[1, 5], accuracy=True)

prob1 = prob2 = None
best_acc1 = 0.0

for epoch in range(args.num_epochs + 1):
    lr = args.lr if epoch < 40 else args.lr / 10
    for pg in optimizer1.param_groups:
        pg['lr'] = lr
    for pg in optimizer2.param_groups:
        pg['lr'] = lr

    eval_loader    = loader.run('eval_train')
    web_valloader  = loader.run('test')

    if epoch < warm_up:
        warmup_trainloader = loader.run('warmup')
        print('\nWarmup Net1')
        warmup(epoch, net1, optimizer1, warmup_trainloader)
        print('\nWarmup Net2')
        warmup(epoch, net2, optimizer2, warmup_trainloader)
    else:
        pred1 = (prob1 > args.p_threshold)
        pred2 = (prob2 > args.p_threshold)

        print('\nTrain Net1')
        l_loader, u_loader = loader.run('train', pred2, prob2)
        train(epoch, net1, net2, optimizer1, l_loader, u_loader)

        print('\nTrain Net2')
        l_loader, u_loader = loader.run('train', pred1, prob1)
        train(epoch, net2, net1, optimizer2, l_loader, u_loader)

    web_acc = test(epoch, net1, net2, web_valloader)
    line = (f'\n[Epoch {epoch:3d}] WebVision Acc: '
            f'top1={web_acc[0]:.2f}%  top5={web_acc[1]:.2f}%')
    print(line)
    test_log.write(line + '\n')
    test_log.flush()

    if web_acc[0] > best_acc1:
        best_acc1 = web_acc[0]
        ckpt_path = os.path.join(args.ckpt_dir, f'{args.exp_name}_best.pth.tar')
        torch.save({'net1': net1.state_dict(), 'net2': net2.state_dict(),
                    'epoch': epoch, 'web_acc': web_acc}, ckpt_path)

    print('\n==== net 1 evaluate training data loss ====')
    prob1, all_loss[0] = eval_train(net1, all_loss[0])
    print('\n==== net 2 evaluate training data loss ====')
    prob2, all_loss[1] = eval_train(net2, all_loss[1])
    torch.save(all_loss, os.path.join(args.ckpt_dir, f'{args.exp_name}_loss.pth.tar'))


# ============================================================================
# Final summary
# ============================================================================
final_line = f'\n[FINAL] {args.exp_name}  |  best_top1={best_acc1:.2f}%'
print(final_line)
test_log.write(final_line + '\n')
test_log.close()
stats_log.close()
