import torch.nn as nn
from .PreResNet import PreActResNet, PreActResNetFC, PreActBlock
from .InceptionResNetV2 import InceptionResNetV2
from .clip import CLIPViT



def PreActResNet18(num_classes=10):
    return PreActResNet(PreActBlock, [2,2,2,2], num_classes=num_classes)

def PreActResNetFC18(num_classes=10):
    return PreActResNetFC(PreActBlock, [2,2,2,2], num_classes=num_classes)


def resnet50(num_classes=14):
    import torchvision.models as models
    model_ft = models.resnet50(pretrained=True)
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, num_classes)
    return model_ft



def get_model(args):
    assert args.arc in ['preact18', 'resnet50', 'InceptionResNetV2', 'clip', 'preact18fc'], \
        f'model architecture {args.arc} is not supported'
    if args.arc == 'preact18':
        return PreActResNet18(args.num_classes)
    elif args.arc == 'resnet50':
        return resnet50(args.num_classes)
    elif args.arc == 'InceptionResNetV2':
        return InceptionResNetV2(args.num_classes)
    elif args.arc == 'clip':
        return CLIPViT(args.num_classes, args.dataset)
    elif args.arc == 'preact18fc':
        return PreActResNetFC18(args.num_classes)
