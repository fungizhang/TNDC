"""
Time OT-Filter's pre-correction pass on CIFAR-10 / CIFAR-100.

OT-Filter does NOT use pretrained CLIP / DINOv2 features. It uses the
penultimate features of a ResNet-18 trained from scratch on the noisy labels
with cross-entropy for `warm_up` epochs (10 on CIFAR-10, 30 on CIFAR-100, per
the official Train_CIFAR_runable.py). Only after warm-up are the OT-Filter
correction calls made — and they are called every epoch from then on.

For Table R4.1 we treat the FIRST OT-Filter call (the one made immediately
after warm-up) as the label pre-correction. Its wall-clock breakdown:
  1. feature extraction over the whole training set
  2. k_barycenter per class (the dominant inner cost: Sinkhorn iterations)
  3. label_reg + label_propagation_analysis (global OT plan over N samples)
  4. a second pass: extract clean barycenter then re-run label_reg

This is the *only fair* counterpart to TNDC's "one-off preprocessing" cost,
because in OT-Filter the per-epoch correction call is the same routine.

Two run modes are supported:
  (A) --skip_warmup  — use a randomly-initialised ResNet-18 just to measure
      the OT-Filter routines themselves. Faster and the routines' cost is
      independent of the weights. Use this if you only need the OT cost.
  (B) (default) full warm-up: train ResNet-18 with cross-entropy for the
      method's prescribed number of epochs, then time one OT-Filter call.
      This is what the paper actually pays.

Usage (CIFAR-10, full warm-up):
    python time_otfilter_precorrection.py --dataset cifar10
Usage (CIFAR-100, OT routines only):
    python time_otfilter_precorrection.py --dataset cifar100 --skip_warmup

Output: stdout + JSON at results/timing_otfilter_{dataset}.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim


def add_otfilter_to_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, '..', '6_OT-Filter'),
        os.path.join(here, '6_OT-Filter'),
        '/mnt/zfj/projects/paper1/TNDC-main/6_OT-Filter',
    ]
    for c in candidates:
        if os.path.isdir(c):
            sys.path.insert(0, c)
            return c
    raise FileNotFoundError(
        "Could not locate 6_OT-Filter directory. Edit `add_otfilter_to_path` "
        "or run from the TNDC-main directory."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='cifar10',
                   choices=['cifar10', 'cifar100'])
    p.add_argument('--data_root', type=str, default=None,
                   help='CIFAR root (defaults match OT-Filter Train_CIFAR_runable.py).')
    p.add_argument('--noisy_label_file', type=str, default=None,
                   help='JSON of noisy labels. Defaults to '
                        '{data_root}/noise_file/{dataset}_idn_0.6 '
                        '(matches the default 60% IDN we report elsewhere).')
    p.add_argument('--batch_size', type=int, default=128,
                   help="OT-Filter default.")
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--lambd', type=float, default=10.0,
                   help="OT-Filter Sinkhorn regulariser (default 10).")
    p.add_argument('--barycenter_number', type=int, default=1,
                   help="Number of barycentres per class (OT-Filter default 1).")
    p.add_argument('--skip_warmup', action='store_true',
                   help='Skip ResNet-18 warm-up and time only the OT routines '
                        'on a randomly-initialised network. The OT cost is '
                        'independent of network weights.')
    p.add_argument('--warm_up_epochs', type=int, default=None,
                   help='Override warm-up epochs. Defaults to 10 for CIFAR-10 '
                        'and 30 for CIFAR-100 (matches the official script).')
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', type=str, default=None)
    args = p.parse_args()

    if args.output is None:
        args.output = f'results/timing_otfilter_{args.dataset}.json'

    add_otfilter_to_path()
    # OT-Filter imports
    from CIFAR_Dataset import cifar_dataset
    from model import ResNet18
    from opt import k_barycenter, label_reg, label_propagation_analysis
    from scipy.spatial.distance import cdist
    import torchvision.transforms as transforms

    device = torch.device(args.device)
    print(f"[setup] device: {device}")

    # ----- defaults that mirror Train_CIFAR_runable.py -----
    if args.dataset == 'cifar10':
        num_class = 10
        default_root = '/mnt/zfj/dataset/cifar-10-batches-py'
        default_warm = 10
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    else:
        num_class = 100
        default_root = '/mnt/zfj/dataset/cifar-100-python'
        default_warm = 30
        mean, std = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2761)

    root = args.data_root or default_root
    warm_up = args.warm_up_epochs if args.warm_up_epochs is not None else default_warm

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # ----- noisy labels -----
    if args.noisy_label_file is None:
        args.noisy_label_file = os.path.join(
            root, 'noise_file', f'{args.dataset}_idn_0.6')
    with open(args.noisy_label_file) as f:
        noisy_label = json.load(f)
    print(f"[load] noisy labels: {args.noisy_label_file} "
          f"({len(noisy_label)} samples)")

    # ----- dataset / loader -----
    train_set = cifar_dataset(args.dataset, transform_train, 'train', root,
                              selected=[], noisy_label=noisy_label)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers)

    # ----- network -----
    net = ResNet18(num_classes=num_class).to(device)
    optimizer = optim.SGD(net.parameters(), lr=args.lr,
                          momentum=0.9, weight_decay=5e-4)

    # ----- warm-up (cross-entropy training, no OT) -----
    t_warm = 0.0
    if not args.skip_warmup:
        print(f"\n[warmup] {warm_up} epochs of cross-entropy ...")
        net.train()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        tw0 = time.perf_counter()
        for ep in range(warm_up):
            for inputs, targets, _ in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs, _ = net(inputs)
                loss = F.cross_entropy(outputs, targets)
                loss.backward()
                optimizer.step()
            if (ep + 1) % max(1, warm_up // 5) == 0:
                print(f"  warm-up epoch {ep+1}/{warm_up}")
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_warm = time.perf_counter() - tw0
        print(f"[warmup] total {t_warm:.1f} s = {t_warm/60:.2f} min")
    else:
        print("\n[warmup] SKIPPED (--skip_warmup); using random ResNet-18.")

    # ----- ONE OT-Filter pre-correction pass -----
    # This is verbatim the OT_Filter() body of Train_CIFAR_runable.py, minus
    # the MixMatch tail and with timing hooks.
    print("\n[time] running ONE OT-Filter pre-correction pass ...")
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_pc0 = time.perf_counter()

    # (a) feature extraction
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_a0 = time.perf_counter()
    net.eval()
    eval_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers)
    train_feature, train_label_arr, train_sample_id = [], [], []
    with torch.no_grad():
        for inputs, targets, sample_id in eval_loader:
            inputs = inputs.to(device)
            _, feature = net(inputs)
            train_feature.append(feature.cpu().numpy())
            train_label_arr.append(targets.numpy())
            train_sample_id.append(sample_id.numpy())
    train_feature = np.concatenate(train_feature, axis=0)
    train_label_arr = np.concatenate(train_label_arr, axis=0)
    train_sample_id = np.concatenate(train_sample_id, axis=0)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_features = time.perf_counter() - t_a0
    print(f"  [a] feature extraction:        {t_features:6.1f} s   "
          f"(shape={train_feature.shape})")

    # (b) per-class barycentres (Sinkhorn — the OT-Filter inner loop)
    t_b0 = time.perf_counter()
    barycenter, barycenter_class = [], []
    for class_id in range(num_class):
        sample_feature = train_feature[np.where(train_label_arr == class_id)]
        center = k_barycenter(sample_feature.transpose(),
                              args.barycenter_number, args.lambd)
        barycenter_class += [class_id] * args.barycenter_number
        barycenter += center.transpose().tolist()
    barycenter = np.array(barycenter)
    t_barycenters = time.perf_counter() - t_b0
    print(f"  [b] per-class k_barycenter:    {t_barycenters:6.1f} s   "
          f"({num_class} classes)")

    # (c) global OT plan: barycentres -> samples
    t_c0 = time.perf_counter()
    barycenter_weight = (np.ones(args.barycenter_number * num_class)
                         / (args.barycenter_number * num_class))
    train_sample_weight = np.ones(len(train_feature)) / len(train_feature)
    cost_matrix = cdist(barycenter, train_feature, metric='euclidean')
    opt_result = label_reg(barycenter_weight, train_sample_weight, cost_matrix,
                           barycenter_class, num_class, args.lambd)
    _, label_propagation = label_propagation_analysis(
        opt_result, barycenter_class, num_class)
    t_ot1 = time.perf_counter() - t_c0
    print(f"  [c] global OT (1st pass):      {t_ot1:6.1f} s")

    # (d) refined barycentres + 2nd OT (full method)
    t_d0 = time.perf_counter()
    EM_feature = train_feature[np.where(train_label_arr == label_propagation)]
    EM_label = train_label_arr[np.where(train_label_arr == label_propagation)]
    EM_barycenter, barycenter_class = [], []
    for class_id in range(num_class):
        sample_feature = EM_feature[np.where(EM_label == class_id)]
        if sample_feature.shape[0] == 0:
            continue
        center = k_barycenter(sample_feature.transpose(),
                              args.barycenter_number, args.lambd)
        barycenter_class += [class_id] * args.barycenter_number
        EM_barycenter += center.transpose().tolist()
    EM_barycenter = np.array(EM_barycenter)
    barycenter_weight_2 = (np.ones(len(barycenter_class))
                           / max(1, len(barycenter_class)))
    cost_matrix = cdist(EM_barycenter, train_feature, metric='euclidean')
    opt_result = label_reg(barycenter_weight_2, train_sample_weight, cost_matrix,
                           barycenter_class, num_class, args.lambd)
    _, label_propagation = label_propagation_analysis(
        opt_result, barycenter_class, num_class)
    t_ot2 = time.perf_counter() - t_d0
    print(f"  [d] refined barycentres + OT:  {t_ot2:6.1f} s")

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_pc = time.perf_counter() - t_pc0

    print("\n" + "=" * 72)
    print(f" OT-Filter pre-correction timing ({args.dataset})")
    print("=" * 72)
    print(f"  Samples:                       {len(train_feature)}")
    print(f"  Classes:                       {num_class}")
    print(f"  Warm-up (CE training):         {t_warm:.1f} s   = {t_warm/60:.2f} min")
    print(f"  Pre-correction breakdown:")
    print(f"    (a) feature extraction:      {t_features:.1f} s")
    print(f"    (b) per-class barycentres:   {t_barycenters:.1f} s")
    print(f"    (c) 1st global OT:           {t_ot1:.1f} s")
    print(f"    (d) refined + 2nd OT:        {t_ot2:.1f} s")
    print(f"  Pre-correction TOTAL:          {t_pc:.1f} s   = {t_pc/60:.2f} min")
    if not args.skip_warmup:
        print(f"  Warm-up + Pre-correction:    {t_warm + t_pc:.1f} s   "
              f"= {(t_warm + t_pc)/60:.2f} min")
    print("=" * 72)

    out = {
        'method': 'OT-Filter',
        'dataset': args.dataset,
        'n_samples': int(len(train_feature)),
        'n_class': int(num_class),
        'skip_warmup': bool(args.skip_warmup),
        'warm_up_epochs': int(warm_up) if not args.skip_warmup else 0,
        'warmup_total_s': float(t_warm),
        'precorrect_total_s': float(t_pc),
        'precorrect_total_min': float(t_pc / 60),
        'breakdown_s': {
            'feature_extraction': float(t_features),
            'per_class_barycenter': float(t_barycenters),
            'global_ot_pass1': float(t_ot1),
            'refined_barycenter_ot_pass2': float(t_ot2),
        },
        'lambda': float(args.lambd),
        'barycenter_number': int(args.barycenter_number),
        'batch_size': int(args.batch_size),
    }
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] -> {args.output}")


if __name__ == '__main__':
    main()
