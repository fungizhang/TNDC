from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import random
import numpy as np
from PIL import Image
import json
import os
import torch

            
def unpickle(file):
    import _pickle as cPickle
    with open(file, 'rb') as fo:
        dict = cPickle.load(fo, encoding='latin1')
    return dict

class cifar_dataset(Dataset): 
    def __init__(self, dataset, r, noise_mode, root_dir, transform, mode, noise_file='', pred=[], probability=[], log=''): 
        
        self.r = r # noise ratio
        self.transform = transform
        self.mode = mode  
        # 有噪声标签json文件时关闭
        os.makedirs(os.path.join(root_dir, 'noise_file'), exist_ok=True)
        noise_file = noise_file or os.path.join(root_dir, 'noise_file', dataset + '_' + noise_mode + '_' + str(r))


        # 定义 CIFAR-10 的标准非对称噪声映射（参考：https://arxiv.org/abs/1803.11364）
        # if dataset=='cifar10':
        #     asym_transition = {0: 0, 1: 1, 2: 0, 3: 5, 4: 7, 5: 3, 6: 6, 7: 7, 8: 8, 9: 1}
        # elif dataset=='cifar100':
        #     ### version 1
        #     # # CIFAR-100 通常不使用固定 asym 映射；若必须使用，可扩展，但一般用其他方式
        #     # # 这里为了兼容性，仍使用循环右移（或可抛出警告）
        #     # print("Warning: Asymmetric noise for CIFAR-100 is not standard. Using cyclic shift.")
        #     # asym_transition = {}
        #     # for i in range(99):
        #     #     asym_transition[i] = i + 1
        #     # asym_transition[99] = 0

        #     ### version 2
        #     # Use pairwise swapping for asymmetric noise: randomly select 50 classes and form 25 pairs
        #     np.random.seed(42)  # for reproducibility; remove or change if you want randomness across runs
        #     num_classes = 100
        #     asym_transition = {i: i for i in range(num_classes)}  # identity by default
        #     selected_classes = np.random.choice(num_classes, size=50, replace=False).tolist()
        #     np.random.shuffle(selected_classes)
        #     # Pair them: (0,1), (2,3), ..., (48,49)
        #     for i in range(0, 50, 2):
        #         cls_a = selected_classes[i]
        #         cls_b = selected_classes[i + 1]
        #         asym_transition[cls_a] = cls_b
        #         asym_transition[cls_b] = cls_a
        # else:
        #     raise ValueError("Unsupported number of classes for asymmetric noise.")

        # 定义非对称噪声映射：统一使用 pairwise swapping 策略
        if dataset in ['cifar10', 'cifar100']:
            np.random.seed(42)  # for reproducibility
            num_classes = 10 if dataset == 'cifar10' else 100
            asym_transition = {i: i for i in range(num_classes)}  # identity by default

            # 随机选择一半的类别进行两两配对交换
            change_size = 50 if dataset == 'cifar100' else 6
            selected_classes = np.random.choice(num_classes, size=change_size, replace=False).tolist()
            np.random.shuffle(selected_classes)
            for i in range(0, len(selected_classes), 2):
                cls_a = selected_classes[i]
                cls_b = selected_classes[i + 1]
                asym_transition[cls_a] = cls_b
                asym_transition[cls_b] = cls_a
            print("asym_transition",asym_transition)
        else:
            raise ValueError("Unsupported dataset for asymmetric noise.")
     

        if self.mode=='test':
            if dataset=='cifar10':                
                test_dic = unpickle('%s/test_batch'%root_dir)
                self.test_data = test_dic['data']
                self.test_data = self.test_data.reshape((10000, 3, 32, 32))
                self.test_data = self.test_data.transpose((0, 2, 3, 1))  
                self.test_label = test_dic['labels']
            elif dataset=='cifar100':
                test_dic = unpickle('%s/test'%root_dir)
                self.test_data = test_dic['data']
                self.test_data = self.test_data.reshape((10000, 3, 32, 32))
                self.test_data = self.test_data.transpose((0, 2, 3, 1))  
                self.test_label = test_dic['fine_labels']                            
        else:
            train_data=[]
            train_label=[]
            if dataset=='cifar10': 
                for n in range(1,6):
                    dpath = '%s/data_batch_%d'%(root_dir,n)
                    data_dic = unpickle(dpath)
                    train_data.append(data_dic['data'])
                    train_label = train_label+data_dic['labels']
                train_data = np.concatenate(train_data)
                self.num_class = 10
            elif dataset=='cifar100':    
                train_dic = unpickle('%s/train'%root_dir)
                
                train_data = train_dic['data']
                train_label = train_dic['fine_labels']
                self.num_class = 100
            
            if os.path.exists(noise_file):
                noise_label = json.load(open(noise_file,"r"))
                print("111111111111111111111111111111111")
            elif noise_mode == 'idn':
                data = torch.from_numpy(train_data).float()
                targets = torch.from_numpy(np.array(train_label))
                dataset = zip(data, targets)
                noise_label = self.get_instance_noisy_label(self.r, dataset, targets, self.num_class)
                print("save noisy labels to %s ..."%noise_file)        
                json.dump(noise_label,open(noise_file,"w"))   
            elif noise_mode == 'real':
                print("22222222222222222222222222222222222")
                if dataset == 'cifar10':
                    noise_label = torch.load(os.path.join(os.environ.get('TNDC_CIFARN_ROOT', './datasets/cifar-10-100n/data'), 'CIFAR-10_human.pt'), weights_only=False)
                    noise_label = list(noise_label['worse_label'])
                else:
                    noise_label = torch.load(os.path.join(os.environ.get('TNDC_CIFARN_ROOT', './datasets/cifar-10-100n/data'), 'CIFAR-100_human.pt'), weights_only=False)
                    noise_label = list(noise_label['noisy_label'])
                for i in range(len(noise_label)):
                    noise_label[i] = int(noise_label[i])
            
            elif noise_mode == 'asym_var':
                # Step 1: Identify classes that actually have asymmetric flips (non-identity mapping)
                flip_classes = [c for c in range(self.num_class) if asym_transition[c] != c]
                num_flip_classes = len(flip_classes)

                if num_flip_classes == 0:
                    raise ValueError("No asymmetric flips defined in asym_transition!")

                # Step 2: Generate per-class noise rates only for flip_classes
                np.random.seed(111)
                alpha = 1.0
                beta_param = alpha * (1 - r) / r if r > 0 else 1e-5

                # Sample noise rates for flip classes
                flip_class_noise_rates = np.random.beta(alpha, beta_param, num_flip_classes)
                # Normalize so that their MEAN equals r
                flip_class_noise_rates = flip_class_noise_rates / flip_class_noise_rates.mean() * r
                flip_class_noise_rates = np.clip(flip_class_noise_rates, 0, 0.9)

                # Step 3: Build full class_noise_rates array (size = num_class)
                class_noise_rates = np.zeros(self.num_class)
                for idx, c in enumerate(flip_classes):
                    class_noise_rates[c] = flip_class_noise_rates[idx]

                print(f"Per-class noise rates (mean over flip classes={class_noise_rates[flip_classes].mean():.3f}):")
                print("Flip classes:", flip_classes)
                print("Noise rates:", class_noise_rates)

                # Step 4: Assign noisy labels
                noise_label = []
                for i in range(len(train_label)):
                    c = train_label[i]
                    if np.random.rand() < class_noise_rates[c]:
                        noise_label.append(asym_transition[c])
                    else:
                        noise_label.append(c)

                # Optional: save to file
                # print("save noisy labels to %s ..." % noise_file)
                # json.dump(noise_label, open(noise_file, "w"))

            else: # sym or asym or str
                print("333333333333333333333333333333333333")
                noise_label = []
                idx = list(range(50000))
                random.shuffle(idx)
                num_noise = int(self.r*50000)            
                noise_idx = idx[:num_noise]
                
                # asym_transition = {}
                # for i in range(self.num_class - 1):
                #     asym_transition[i] = i + 1
                # asym_transition[self.num_class - 1] = 0

                

                noise_class = list(range(self.num_class))
                random.shuffle(noise_class)
                noise_class = noise_class[:int(self.num_class / 2)]

                for i in range(50000):
                    if i in noise_idx:
                        if noise_mode=='sym':
                            noiselabel = random.randint(0, self.num_class - 1)
                            noise_label.append(noiselabel)
                        elif noise_mode=='asym':   
                            noiselabel = asym_transition[train_label[i]]
                            noise_label.append(noiselabel)  
                        elif noise_mode == 'str':
                            if train_label[i] in noise_class:
                                noiselabel = random.randint(0, self.num_class - 1)
                            else:
                                noiselabel = train_label[i]
                            noise_label.append(noiselabel)  
                    else:    
                        noise_label.append(train_label[i])   
                print("save noisy labels to %s ..."%noise_file)        
                json.dump(noise_label,open(noise_file,"w"))

            train_data = train_data.reshape((50000, 3, 32, 32))
            train_data = train_data.transpose((0, 2, 3, 1))

            self.train_data = train_data
            self.noise_label = noise_label
            self.clean_label = train_label
            self.noise_idx = torch.zeros(50000, dtype=torch.bool)
            for i in range(50000):
                if train_label[i] != noise_label[i]:
                    self.noise_idx[i] = 1
            
            self.transition = np.zeros((self.num_class, self.num_class))
            num_per_class = np.zeros(self.num_class)
            for i in range(len(train_label)):
                num_per_class[train_label[i]] += 1
                self.transition[train_label[i]][noise_label[i]] += 1
            
            for i in range(self.num_class):
                self.transition[i] /= num_per_class[i]         
                
    def __getitem__(self, index):        
        if self.mode=='train':
            img, target = self.train_data[index], self.noise_label[index]
            img = Image.fromarray(img)
            img = self.transform(img)
            comple_target = np.random.choice(self.num_class)
            while comple_target == target:
                comple_target = np.random.choice(self.num_class)
            return img, target, comple_target, index  
        elif self.mode=='eval':
            img, target = self.train_data[index], self.noise_label[index]
            img = Image.fromarray(img)
            img = self.transform(img)
            return img, target, target, index  
        elif self.mode=='test':
            img, target = self.test_data[index], self.test_label[index]
            img = Image.fromarray(img)
            img = self.transform(img)            
            return img, target
           
    def __len__(self):
        if self.mode!='test':
            return len(self.train_data)
        else:
            return len(self.test_data)

    def get_instance_noisy_label(self, n, dataset, labels, num_classes, feature_size=3*32*32, norm_std=0.1, seed=1): 
        # n -> noise_rate 
        # dataset -> mnist, cifar10 # not train_loader
        # labels -> labels (targets)
        # label_num -> class number
        # feature_size -> the size of input images (e.g. 28*28)
        # norm_std -> default 0.1
        # seed -> random_seed 
        from math import inf
        from scipy import stats

        print("building dataset...")
        label_num = num_classes
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed(int(seed))

        P = []
        flip_distribution = stats.truncnorm((0 - n) / norm_std, (1 - n) / norm_std, loc=n, scale=norm_std)
        flip_rate = flip_distribution.rvs(labels.shape[0])

        if isinstance(labels, list):
            labels = torch.FloatTensor(labels)
        labels = labels.cuda()

        W = np.random.randn(label_num, feature_size, label_num)


        W = torch.FloatTensor(W).cuda()
        for i, (x, y) in enumerate(dataset):
            # 1*m *  m*10 = 1*10
            x = x.cuda()
            A = x.view(1, -1).mm(W[y]).squeeze(0)
            A[y] = -inf
            A = flip_rate[i] * torch.nn.functional.softmax(A, dim=0)
            A[y] += 1 - flip_rate[i]
            P.append(A)
        P = torch.stack(P, 0).cpu().numpy()
        l = [i for i in range(label_num)]
        new_label = [int(np.random.choice(l, p=P[i])) for i in range(labels.shape[0])]
        record = [[0 for _ in range(label_num)] for i in range(label_num)]

        for a, b in zip(labels, new_label):
            a, b = int(a), int(b)
            record[a][b] += 1


        pidx = np.random.choice(range(P.shape[0]), 1000)
        cnt = 0
        for i in range(1000):
            if labels[pidx[i]] == 0:
                a = P[pidx[i], :]
                cnt += 1
            if cnt >= 10:
                break

        return new_label      
        
        
class cifar_dataloader():  
    def __init__(self, dataset, noise_ratio, noise_mode, batch_size, num_workers, root_dir, model, log='', noise_file=''):
        self.dataset = dataset
        self.r = noise_ratio
        self.noise_mode = noise_mode
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.root_dir = root_dir
        self.model = model
        self.log = log
        self.noise_file = noise_file
        if self.model == 'resnet' or self.model == 'vit': 
            resolution = 32
        else:
            resolution = 224

        if self.dataset=='cifar10':
            self.transform_train = transforms.Compose([
                        transforms.RandomCrop(32, padding=4),
                        transforms.Resize(resolution),
                        transforms.RandomHorizontalFlip(),
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465),(0.2023, 0.1994, 0.2010)),
                    ]) 
            self.transform_test = transforms.Compose([
                        transforms.Resize(resolution),
                        transforms.ToTensor(),
                        transforms.Normalize((0.4914, 0.4822, 0.4465),(0.2023, 0.1994, 0.2010)),
                    ])
        elif self.dataset=='cifar100':
            self.transform_train = transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.Resize(resolution),
                    transforms.RandomHorizontalFlip(),  # 水平翻转：避免左右 bias
                    # 1. 自动增强：自适应调整亮度/对比度/旋转等（CIFAR-100专属策略）
                    transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
                    transforms.ToTensor(),
                    # 2. 随机擦除：模拟遮挡，提升鲁棒性（擦除区域<20%）
                    transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3)),
                    transforms.Normalize(
                        mean=[0.5071, 0.4867, 0.4408],  # CIFAR-100 均值
                        std=[0.2675, 0.2565, 0.2761]    # CIFAR-100 标准差
                    )
                ])
            self.transform_test = transforms.Compose([
                    transforms.Resize(resolution),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.5071, 0.4867, 0.4408],  # CIFAR-100 均值
                        std=[0.2675, 0.2565, 0.2761]    # CIFAR-100 标准差
                    )
                ])
            
    def run(self,mode):
        if mode=='train':
            all_dataset = cifar_dataset(dataset=self.dataset, noise_mode=self.noise_mode, r=self.r, root_dir=self.root_dir, transform=self.transform_train, mode="train",noise_file=self.noise_file)                
            trainloader = DataLoader(
                dataset=all_dataset, 
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers)             
            return trainloader
                                     
        elif mode=='eval':
            all_dataset = cifar_dataset(dataset=self.dataset, noise_mode=self.noise_mode, r=self.r, root_dir=self.root_dir, transform=self.transform_test, mode="eval", noise_file=self.noise_file)                
            trainloader = DataLoader(
                dataset=all_dataset, 
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers)     
            return trainloader
        
        elif mode=='test':
            test_dataset = cifar_dataset(dataset=self.dataset, noise_mode=self.noise_mode, r=self.r, root_dir=self.root_dir, transform=self.transform_test, mode='test')      
            test_loader = DataLoader(
                dataset=test_dataset, 
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers)          
            return test_loader          