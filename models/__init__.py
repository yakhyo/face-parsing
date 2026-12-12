# Copyright 2024-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from torch import nn

from models.bisenet import BiSeNet
from models.segformer import SegFormer

MODELS = ['resnet18', 'resnet34', 'segformer_b0', 'segformer_b1', 'segformer_b2']


def build_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """BiSeNet (resnet18, resnet34) or SegFormer; pretrained loads SegFormer's ImageNet encoder"""
    if name not in MODELS:
        raise ValueError(f'Unknown model {name}, choose from {", ".join(MODELS)}')
    if name.startswith('segformer'):
        return SegFormer(num_classes, variant=name, pretrained=pretrained)
    return BiSeNet(num_classes, backbone_name=name)
