import os.path

import torch
import logging
import numpy as np
from PIL import Image
from torchvision import transforms
from dataloader.utils import MultiAug
from dataloader.lnl_dataset import LNLDataset
from torch.utils.data import DataLoader

class WebVisionLoader:
    def __init__(self, args):
        self.args = args
        self.warmup_batch_size = args.batch_size * 2
        self.train_batch_size = args.batch_size
        self.eval_batch_size = args.batch_size
        self.data_dir = os.path.join(args.data_dir, 'webvision')

        # define transform
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        if args.arc in ['clip']:
            self.transform_weak = transforms.Compose([
                transforms.Resize((256, 256), Image.BILINEAR),
                transforms.RandomCrop((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
            self.transform_strong = transforms.Compose([
                transforms.Resize((256, 256), Image.BILINEAR),
                transforms.RandomCrop((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
            self.transform_train = MultiAug([self.transform_weak, self.transform_strong])
            self.transform_infer = transforms.Compose([
                transforms.Resize((256, 256), Image.BILINEAR),
                transforms.CenterCrop((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
            self.transform_infer_imagenet = transforms.Compose([
                transforms.Resize((256, 256), Image.BILINEAR),
                transforms.CenterCrop((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            self.transform_weak = transforms.Compose([
                transforms.Resize(320),
                transforms.RandomResizedCrop(299),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
            self.transform_strong = transforms.Compose([
                transforms.Resize(320),
                transforms.RandomResizedCrop(299),
                transforms.RandomHorizontalFlip(),
                transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
            self.transform_train = MultiAug([self.transform_weak, self.transform_strong])

            self.transform_infer = transforms.Compose([
                transforms.Resize(320),
                transforms.CenterCrop(299),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
            self.transform_infer_imagenet = transforms.Compose([
                transforms.Resize(320),
                transforms.CenterCrop(299),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

        # train data
        self.train_images = []
        self.train_noisy_labels = []
        self.train_gt_labels = []
        with open(os.path.join(self.data_dir, 'info/train_filelist_google.txt'), 'r') as f:
            for l in f.readlines():
                img, label = l.strip().split(' ')
                label = int(label)
                if label < 50:
                    self.train_images.append(os.path.join(self.data_dir, img))
                    self.train_noisy_labels.append(label)
                    self.train_gt_labels.append(label)
        self.train_gt_labels = np.array(self.train_gt_labels)
        self.train_noisy_labels = np.array(self.train_noisy_labels)

        # valida data
        self.valid_images = []
        self.valid_labels = []
        with open(os.path.join(self.data_dir, 'info/val_filelist.txt'), 'r') as f:
            for l in f.readlines():
                img, label = l.strip().split(' ')
                label = int(label)
                if label < 50:
                    self.valid_images.append(os.path.join(self.data_dir, 'val_images_256', img))
                    self.valid_labels.append(label)

        # test data
        test_data_dir = os.path.join(args.data_dir, 'ILSVRC2012')
        self.test_images = []
        self.test_labels = []
        with open(os.path.join(test_data_dir, 'imagenet_val.txt'), 'r') as f:
            for l in f.readlines():
                img, label = l.strip().split(' ')
                label = int(label)
                if label < 50:
                    self.test_images.append(os.path.join(test_data_dir, 'val', img))
                    self.test_labels.append(label)

        logging.info(f'Train: {len(self.train_images)}, Val: {len(self.valid_images)}, Test: {len(self.test_images)}')

    def run(self, mode, clean_mask=None):
        if mode == 'train':
            dataset = LNLDataset(images=self.train_images,
                                 observed_label=self.train_noisy_labels,
                                 load_func=lambda x: Image.open(x).convert('RGB'),
                                 transform=self.transform_train,
                                 ground_truth_labels=None)
            loader = DataLoader(dataset=dataset,
                                batch_size=self.train_batch_size,
                                shuffle=True,
                                num_workers=8,
                                pin_memory=True)
            return loader
        
        elif mode == 'eval_train':
            dataset = LNLDataset(images=self.train_images,
                                 observed_label=self.train_noisy_labels,
                                 load_func=lambda x: Image.open(x).convert('RGB'),
                                 transform=self.transform_infer,
                                 ground_truth_labels=None)
            loader = DataLoader(dataset=dataset,
                                batch_size=self.eval_batch_size,
                                shuffle=False,
                                num_workers=8,
                                pin_memory=True)
            return loader

        elif mode == 'ssl':
            assert clean_mask is not None

            # generate labeled dataloader
            labeled_idx = torch.nonzero(clean_mask, as_tuple=False).squeeze(1).tolist()
            labeled_dataset = LNLDataset(images=[self.train_images[i] for i in labeled_idx],
                                         observed_label=[self.train_noisy_labels[i] for i in labeled_idx],
                                         load_func=lambda x: Image.open(x).convert('RGB'),
                                         transform=self.transform_train,
                                         ground_truth_labels=None)
            labeled_loader = DataLoader(dataset=labeled_dataset,
                                        batch_size=self.train_batch_size,
                                        shuffle=True,
                                        num_workers=8,
                                        pin_memory=True)

            # generate unlabeled dataloader
            unlabeled_idx = torch.nonzero(~clean_mask, as_tuple=False).squeeze(1).tolist()
            unlabeled_dataset = LNLDataset(images=[self.train_images[i] for i in unlabeled_idx],
                                           observed_label=[self.train_noisy_labels[i] for i in unlabeled_idx],
                                           load_func=lambda x: Image.open(x).convert('RGB'),
                                           transform=self.transform_train,
                                           ground_truth_labels=None)
            unlabeled_loader = DataLoader(dataset=unlabeled_dataset,
                                          batch_size=self.train_batch_size,
                                          shuffle=True,
                                          num_workers=8,
                                          pin_memory=True)
            
            logging.info(f'|labeled set|: {len(labeled_idx)}, |unlabeled_set|: {len(unlabeled_idx)}')

            return labeled_loader, unlabeled_loader

        elif mode == 'valid':
            dataset = LNLDataset(images=self.valid_images,
                                 observed_label=self.valid_labels,
                                 load_func=lambda x: Image.open(x).convert('RGB'),
                                 transform=self.transform_infer,
                                 ground_truth_labels=self.valid_labels)
            loader = DataLoader(dataset=dataset,
                                batch_size=self.eval_batch_size,
                                shuffle=False,
                                num_workers=8,
                                pin_memory=True)
            return loader
        elif mode == 'test':
            dataset = LNLDataset(images=self.test_images,
                                 observed_label=self.test_labels,
                                 load_func=lambda x: Image.open(x).convert('RGB'),
                                 transform=self.transform_infer_imagenet,
                                 ground_truth_labels=self.test_labels)
            loader = DataLoader(dataset=dataset,
                                batch_size=self.eval_batch_size,
                                shuffle=False,
                                num_workers=8,
                                pin_memory=True)
            return loader
