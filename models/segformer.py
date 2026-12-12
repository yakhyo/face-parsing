# Copyright 2024-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers (https://arxiv.org/abs/2105.15203)"""

import math
import os
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import StochasticDepth

__all__ = ['SegFormer']

# Encoder widths and depths, and decoder width, for each variant (Table 6 of the paper)
CONFIGS = {
    'segformer_b0': {'embed_dims': (32, 64, 160, 256), 'depths': (2, 2, 2, 2), 'decoder_dim': 256},
    'segformer_b1': {'embed_dims': (64, 128, 320, 512), 'depths': (2, 2, 2, 2), 'decoder_dim': 256},
    'segformer_b2': {'embed_dims': (64, 128, 320, 512), 'depths': (3, 4, 6, 3), 'decoder_dim': 768},
}


class OverlapPatchEmbed(nn.Module):
    """Strided convolution with overlapping windows that turns an image or feature map into tokens"""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=stride, padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tuple[Tensor, int, int]:
        x = self.proj(x)
        h, w = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), h, w


class EfficientSelfAttention(nn.Module):
    """Multi-head self-attention whose keys and values come from a map shrunk sr_ratio times on each side"""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        b, n, c = x.shape
        head_dim = c // self.num_heads

        q = self.q(x).reshape(b, n, self.num_heads, head_dim).transpose(1, 2)

        if self.sr_ratio > 1:
            x = x.transpose(1, 2).reshape(b, c, h, w)
            x = self.sr(x).flatten(2).transpose(1, 2)
            x = self.norm(x)

        k = self.k(x).reshape(b, -1, self.num_heads, head_dim).transpose(1, 2)
        v = self.v(x).reshape(b, -1, self.num_heads, head_dim).transpose(1, 2)

        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class MixFFN(nn.Module):
    """MLP with a 3x3 depthwise convolution between its layers, which gives the encoder its sense of position"""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        x = self.fc1(x)
        b, _, c = x.shape
        x = x.transpose(1, 2).reshape(b, c, h, w)
        x = self.dwconv(x).flatten(2).transpose(1, 2)
        x = self.act(x)
        return self.fc2(x)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: efficient self-attention, then Mix-FFN"""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int, sr_ratio: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MixFFN(dim, dim * mlp_ratio)
        self.drop_path = StochasticDepth(drop_path, mode='row')

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), h, w))
        x = x + self.drop_path(self.mlp(self.norm2(x), h, w))
        return x


class MiTStage(nn.Module):
    """One encoder stage: patch embedding, transformer blocks, then a layer norm"""

    def __init__(
        self,
        in_channels: int,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        mlp_ratio: int,
        patch_size: int,
        stride: int,
        drop_paths: Sequence[float],
    ) -> None:
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(in_channels, dim, patch_size, stride)
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads, mlp_ratio, sr_ratio, p) for p in drop_paths])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        x, h, w = self.patch_embed(x)
        for block in self.blocks:
            x = block(x, h, w)
        x = self.norm(x)
        return x.transpose(1, 2).reshape(x.shape[0], -1, h, w)


class MixTransformer(nn.Module):
    """MiT encoder: four stages, with outputs at 1/4, 1/8, 1/16 and 1/32 of the input size"""

    def __init__(
        self,
        embed_dims: Sequence[int],
        depths: Sequence[int],
        num_heads: Sequence[int] = (1, 2, 5, 8),
        sr_ratios: Sequence[int] = (8, 4, 2, 1),
        mlp_ratio: int = 4,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        drop_paths = torch.linspace(0, drop_path_rate, sum(depths)).tolist()

        self.stages = nn.ModuleList()
        in_channels = 3
        for i, depth in enumerate(depths):
            start = sum(depths[:i])
            self.stages.append(
                MiTStage(
                    in_channels,
                    embed_dims[i],
                    num_heads[i],
                    sr_ratios[i],
                    mlp_ratio,
                    patch_size=7 if i == 0 else 3,
                    stride=4 if i == 0 else 2,
                    drop_paths=drop_paths[start : start + depth],
                )
            )
            in_channels = embed_dims[i]

    def forward(self, x: Tensor) -> List[Tensor]:
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class MLPDecoder(nn.Module):
    """All-MLP decoder: bring the four encoder outputs to one width and to 1/4 size, fuse them and classify"""

    def __init__(self, in_channels: Sequence[int], dim: int, num_classes: int) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, dim, kernel_size=1) for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * len(in_channels), dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(0.1)
        self.classifier = nn.Conv2d(dim, num_classes, kernel_size=1)

    def forward(self, features: List[Tensor]) -> Tensor:
        size = features[0].shape[2:]
        x = [
            F.interpolate(proj(feature), size=size, mode='bilinear', align_corners=False)
            for proj, feature in zip(self.proj, features)
        ]
        x = self.fuse(torch.cat(x, dim=1))
        return self.classifier(self.dropout(x))


class SegFormer(nn.Module):
    """SegFormer returning class scores at the input resolution"""

    def __init__(self, num_classes: int, variant: str = 'segformer_b0', pretrained: bool = False) -> None:
        super().__init__()
        if variant not in CONFIGS:
            raise ValueError(f'Unknown SegFormer variant {variant}, choose from {", ".join(CONFIGS)}')
        config = CONFIGS[variant]

        self.encoder = MixTransformer(config['embed_dims'], config['depths'])
        self.decoder = MLPDecoder(config['embed_dims'], config['decoder_dim'], num_classes)
        self.apply(self._init_weights)

        if pretrained:  # ImageNet encoder from utils/convert_mit.py
            path = f'./weights/{variant.replace("segformer", "mit")}.pt'
            if not os.path.exists(path):
                raise FileNotFoundError(f'{path} not found, run python utils/convert_mit.py first')
            self.encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
            nn.init.normal_(m.weight, mean=0.0, std=math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[2:]
        x = self.decoder(self.encoder(x))
        return F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
