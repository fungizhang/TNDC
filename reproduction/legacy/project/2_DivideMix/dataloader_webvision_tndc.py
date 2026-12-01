"""
WebVision dataloader with optional TNDC label injection.

This is a minimally-modified version of `dataloader_webvision.py` that adds
support for replacing the noisy training labels with TNDC-corrected labels
loaded from a JSON file.

Usage:
    loader = webvision_dataloader(
        batch_size=32, num_class=50, num_workers=5,
        root_dir='/mnt/zfj/dataset/others/',
        log=stats_log,
        tndc_label_path='/path/to/dino_mod_labels_*.json',  # optional
    )

If `tndc_label_path` is None the loader behaves identically to the original.

CRITICAL — ordering invariant:
    The TNDC JSON must be aligned 1:1 with the training samples produced by
    iterating `info/train_filelist_google.txt` and keeping rows whose
    target < num_class. This is exactly the order produced by
    `_load_webvision_filelist` in TNDC_mod_labels_mllm.py, so as long as both
    were run on the same filelist with the same num_class, alignment holds.
"""

import os
import json
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.transforms.autoaugment import AutoAugment, AutoAugmentPolicy
from PIL import Image


# ============================================================================
# ImageNet val (used as out-of-distribution test set, identical to original)
# ============================================================================
class imagenet_dataset(Dataset):
    def __init__(self, root_dir, transform, num_class):
        self.root = root_dir + 'imagenet/val/'
        self.transform = transform
        self.val_data = []
        for c in range(0, num_class):
            imgs = os.listdir(self.root + str(c))
            for img in imgs:
                self.val_data.append([c, os.path.join(self.root, str(c), img)])

    def __getitem__(self, index):
        data = self.val_data[index]
        target = data[0]
        image = Image.open(data[1]).convert('RGB')
        return self.transform(image), target

    def __len__(self):
        return len(self.val_data)


# ============================================================================
# WebVision train/test
# ============================================================================
class webvision_dataset(Dataset):
    """Drop-in replacement for the original `webvision_dataset`.

    New optional argument `tndc_labels`:
        list[int] of length == number of training samples (after num_class
        filtering), aligned with the order in `info/train_filelist_google.txt`.
        When provided, train_labels[img_path] is overwritten with this list.
    """

    def __init__(self, root_dir, transform, mode, num_class,
                 pred=None, probability=None, log='',
                 tndc_labels=None):
        self.root = root_dir
        self.transform = transform
        self.mode = mode

        if self.mode == 'test':
            with open(self.root + 'info/val_filelist.txt') as f:
                lines = f.readlines()
            self.val_imgs = []
            self.val_labels = {}
            for line in lines:
                img, target = line.split()
                target = int(target)
                if target < num_class:
                    self.val_imgs.append(img)
                    self.val_labels[img] = target
            return

        # ---- training-side branches (warmup / labeled / unlabeled / all) ----
        with open(self.root + 'info/train_filelist_google.txt') as f:
            lines = f.readlines()

        train_imgs = []
        original_labels_in_order = []
        for line in lines:
            img, target = line.split()
            target = int(target)
            if target < num_class:
                train_imgs.append(img)
                original_labels_in_order.append(target)

        # Build the path → label dict, optionally injecting TNDC labels.
        self.train_labels = {}
        if tndc_labels is None:
            for img, t in zip(train_imgs, original_labels_in_order):
                self.train_labels[img] = t
        else:
            if len(tndc_labels) != len(train_imgs):
                raise ValueError(
                    f"TNDC label length mismatch: {len(tndc_labels)} labels "
                    f"vs {len(train_imgs)} training samples. Make sure the "
                    f"JSON was produced for the same num_class={num_class} "
                    f"and the same train_filelist_google.txt."
                )
            for img, t in zip(train_imgs, tndc_labels):
                self.train_labels[img] = int(t)

        if self.mode == 'all':
            self.train_imgs = train_imgs
        elif self.mode == 'labeled':
            assert pred is not None and probability is not None
            pred_idx = pred.nonzero()[0]
            self.train_imgs = [train_imgs[i] for i in pred_idx]
            self.probability = [probability[i] for i in pred_idx]
            print("%s data has a size of %d" % (self.mode, len(self.train_imgs)))
            if log:
                log.write('Number of labeled samples: %d\n' % pred.sum())
                log.flush()
        elif self.mode == 'unlabeled':
            assert pred is not None
            pred_idx = (1 - pred).nonzero()[0]
            self.train_imgs = [train_imgs[i] for i in pred_idx]
            print("%s data has a size of %d" % (self.mode, len(self.train_imgs)))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def __getitem__(self, index):
        if self.mode == 'labeled':
            img_path = self.train_imgs[index]
            target = self.train_labels[img_path]
            prob = self.probability[index]
            image = Image.open(self.root + img_path).convert('RGB')
            return self.transform(image), self.transform(image), target, prob
        elif self.mode == 'unlabeled':
            img_path = self.train_imgs[index]
            image = Image.open(self.root + img_path).convert('RGB')
            return self.transform(image), self.transform(image)
        elif self.mode == 'all':
            img_path = self.train_imgs[index]
            target = self.train_labels[img_path]
            image = Image.open(self.root + img_path).convert('RGB')
            return self.transform(image), target, index
        elif self.mode == 'test':
            img_path = self.val_imgs[index]
            target = self.val_labels[img_path]
            image = Image.open(self.root + 'val_images_256/' + img_path).convert('RGB')
            return self.transform(image), target

    def __len__(self):
        return len(self.val_imgs) if self.mode == 'test' else len(self.train_imgs)


# ============================================================================
# Loader (factory)
# ============================================================================
class webvision_dataloader:

    def __init__(self, batch_size, num_class, num_workers, root_dir, log,
                 tndc_label_path=None):
        self.batch_size = batch_size
        self.num_class = num_class
        self.num_workers = num_workers
        self.root_dir = root_dir
        self.log = log

        # Load TNDC labels once at loader construction time. They will be
        # passed into every call to webvision_dataset(...).
        self.tndc_labels = None
        if tndc_label_path is not None:
            if not os.path.isfile(tndc_label_path):
                raise FileNotFoundError(
                    f"TNDC label file not found: {tndc_label_path}"
                )
            with open(tndc_label_path, 'r') as f:
                self.tndc_labels = [int(x) for x in json.load(f)]
            print(f"[loader] loaded TNDC labels: {len(self.tndc_labels)} entries "
                  f"from {tndc_label_path}")

        self.transform_train = transforms.Compose([
            transforms.Resize(320),
            transforms.RandomResizedCrop(299),
            transforms.RandomHorizontalFlip(),
            AutoAugment(policy=AutoAugmentPolicy.IMAGENET),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.transform_test = transforms.Compose([
            transforms.Resize(320),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.transform_imagenet = transforms.Compose([
            transforms.Resize(320),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def _make_dataset(self, mode, transform, **kw):
        # Test mode never needs TNDC labels (val set is clean).
        injected = None if mode == 'test' else self.tndc_labels
        return webvision_dataset(
            root_dir=self.root_dir, transform=transform, mode=mode,
            num_class=self.num_class, log=self.log,
            tndc_labels=injected, **kw,
        )

    def run(self, mode, pred=None, prob=None):
        if mode == 'warmup':
            ds = self._make_dataset('all', self.transform_train)
            return DataLoader(ds, batch_size=self.batch_size * 2, shuffle=True,
                              num_workers=self.num_workers, pin_memory=False)

        elif mode == 'train':
            assert pred is not None and prob is not None
            labeled = self._make_dataset('labeled', self.transform_train,
                                         pred=pred, probability=prob)
            unlabeled = self._make_dataset('unlabeled', self.transform_train,
                                           pred=pred)
            l_loader = DataLoader(labeled, batch_size=self.batch_size,
                                  shuffle=True, num_workers=self.num_workers,
                                  pin_memory=False)
            u_loader = DataLoader(unlabeled, batch_size=self.batch_size,
                                  shuffle=True, num_workers=self.num_workers,
                                  pin_memory=False)
            return l_loader, u_loader

        elif mode == 'test':
            ds = self._make_dataset('test', self.transform_test)
            return DataLoader(ds, batch_size=self.batch_size * 4, shuffle=False,
                              num_workers=self.num_workers, pin_memory=False)

        elif mode == 'eval_train':
            ds = self._make_dataset('all', self.transform_test)
            return DataLoader(ds, batch_size=self.batch_size * 4, shuffle=False,
                              num_workers=self.num_workers, pin_memory=False)

        elif mode == 'imagenet':
            ds = imagenet_dataset(root_dir=self.root_dir,
                                  transform=self.transform_imagenet,
                                  num_class=self.num_class)
            return DataLoader(ds, batch_size=self.batch_size * 4, shuffle=False,
                              num_workers=self.num_workers, pin_memory=False)
        else:
            raise ValueError(f"Unknown mode: {mode}")
