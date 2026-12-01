"""Extract CIFAR DINOv2 features in official sample order, without augmentation.

This replaces the old edit-in-place script (which defaulted to CIFAR-100 test
features). WebVision and Clothing1M have separate extractor entry points.
"""
import argparse
import pickle
from pathlib import Path


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset_name', choices=['cifar10', 'cifar100'], required=True)
    p.add_argument('--root', required=True, help='Exact CIFAR pickle directory')
    p.add_argument('--split', choices=['train', 'test'], default='train')
    p.add_argument('--save_path', default=None)
    p.add_argument('--dino_repo', default='./third_party/dinov2')
    p.add_argument('--dino_weight', default='./pretrained/dinov2_vitl14_reg4_pretrain.pth')
    p.add_argument('--dino_arch', default='dinov2_vitl14_reg')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--device', default=None)
    return p


def main():
    args = build_parser().parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from tqdm import tqdm

    root = Path(args.root)
    names = ([f'data_batch_{i}' for i in range(1, 6)] if args.split == 'train' else ['test_batch']) if args.dataset_name == 'cifar10' else [args.split]
    arrays, labels = [], []
    for name in names:
        with (root / name).open('rb') as f:
            batch = pickle.load(f, encoding='latin1')
        arrays.append(batch['data'])
        labels.extend(batch['labels' if args.dataset_name == 'cifar10' else 'fine_labels'])
    data = np.concatenate(arrays).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    if args.dataset_name == 'cifar10':
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    else:
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    tfm = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize(mean, std)])
    # Local nested dataset is safe with num_workers=0 on Windows; use Linux for
    # multiprocessing, as in the paper environment.
    class CIFARImages(Dataset):
        def __len__(self):
            return len(labels)
        def __getitem__(self, i):
            return tfm(Image.fromarray(data[i])), labels[i]

    import os
    workers = 0 if os.name == 'nt' else args.num_workers
    loader = DataLoader(CIFARImages(), batch_size=args.batch_size, shuffle=False, num_workers=workers)
    if not Path(args.dino_repo, 'hubconf.py').is_file() or not Path(args.dino_weight).is_file():
        raise FileNotFoundError('DINOv2 source/weights missing; see docs/DOWNLOADS.md')
    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    model = torch.hub.load(args.dino_repo, args.dino_arch, source='local', pretrained=False)
    model.load_state_dict(torch.load(args.dino_weight, map_location='cpu', weights_only=True))
    model = model.to(device).eval()
    chunks = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc='Extracting features'):
            chunks.append(model(images.to(device)).cpu())
    suffix = '' if args.split == 'train' else '_test'
    output = Path(args.save_path or f'./saved_features/{args.dataset_name}_features_no_aug{suffix}.pth')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'features': torch.cat(chunks), 'labels': torch.tensor(labels),
                'meta': {'dataset': args.dataset_name, 'split': args.split,
                         'dino_arch': args.dino_arch, 'mean': mean, 'std': std,
                         'sample_order': 'official_pickle_order'}}, output)
    print(f'Saved {len(labels)} rows to {output}')


if __name__ == '__main__':
    main()
