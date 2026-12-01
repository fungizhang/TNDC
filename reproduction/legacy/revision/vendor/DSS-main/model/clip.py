import os
import logging
import clip
import torch
import torch.nn as nn
from torchvision.datasets import CIFAR100
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from PIL import Image
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC


class CLIPViT(nn.Module):
    def __init__(self, num_classes, dataset, backbone='ViT-B/16', device="cuda" if torch.cuda.is_available() else "cpu"):
        super(CLIPViT, self).__init__()
        self.clip, _ = clip.load(backbone, device)
        self.clip = self.clip.to(device)
        self.clip.float()
        self.embed_dim = self.clip.visual.proj.data.shape[0]
        self.clip.visual.proj = None
        self.linear = nn.Linear(self.embed_dim, num_classes).to(device)

        # only fintune parameters in transformer blocks
        for name, param in self.clip.named_parameters():
            param.requires_grad_(False)
        for name, param in self.clip.visual.transformer.resblocks.named_parameters():
            param.requires_grad_(True)

        for name, param in self.named_parameters():
            if param.requires_grad:
                logging.info(f"{name}: {param.shape}")
        

    def forward(self, img):
        feat = self.clip.encode_image(img)
        out = self.linear(feat)
        return out

if __name__ == '__main__':
    cifar100 = CIFAR100(root="/data1/data/", download=False, train=False)
    model = CLIPViT(100)

    image, class_id = cifar100[3637]
    n_px = model.clip.visual.input_resolution
    print(n_px)
    transform = Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        lambda image: image.convert("RGB"),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])
    image = transform(image).unsqueeze(0).cuda()
    print(image.dtype)
    out = model(image)
    print(image.shape, out.shape)
