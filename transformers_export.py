# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Convert SegFormer weights to the Hugging Face transformers format. Needs `pip install transformers`."""

import argparse
import re

import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

from models.segformer import CONFIGS, SegFormer
from utils.common import ATTRIBUTES

LABELS = ['background', *ATTRIBUTES]

# Layer names here and in transformers
RENAMES = [
    (r'^encoder\.stages\.(\d)\.patch_embed\.proj\.', r'segformer.encoder.patch_embeddings.\1.proj.'),
    (r'^encoder\.stages\.(\d)\.patch_embed\.norm\.', r'segformer.encoder.patch_embeddings.\1.layer_norm.'),
    (r'^encoder\.stages\.(\d)\.norm\.', r'segformer.encoder.layer_norm.\1.'),
    (r'^encoder\.stages\.(\d)\.blocks\.(\d+)\.', r'segformer.encoder.block.\1.\2.'),
    (r'\.norm1\.', '.layer_norm_1.'),
    (r'\.norm2\.', '.layer_norm_2.'),
    (r'\.attn\.q\.', '.attention.self.query.'),
    (r'\.attn\.k\.', '.attention.self.key.'),
    (r'\.attn\.v\.', '.attention.self.value.'),
    (r'\.attn\.sr\.', '.attention.self.sr.'),
    (r'\.attn\.norm\.', '.attention.self.layer_norm.'),
    (r'\.attn\.proj\.', '.attention.output.dense.'),
    (r'\.mlp\.fc1\.', '.mlp.dense1.'),
    (r'\.mlp\.fc2\.', '.mlp.dense2.'),
    (r'\.mlp\.dwconv\.', '.mlp.dwconv.dwconv.'),
    (r'^decoder\.proj\.(\d)\.', r'decode_head.linear_c.\1.proj.'),
    (r'^decoder\.fuse\.0\.', 'decode_head.linear_fuse.'),
    (r'^decoder\.fuse\.1\.', 'decode_head.batch_norm.'),
    (r'^decoder\.classifier\.', 'decode_head.classifier.'),
]


def convert(state_dict):
    converted = {}
    for name, weight in state_dict.items():
        if re.match(r'decoder\.proj\.\d\.weight', name):
            weight = weight.flatten(1)  # a 1x1 convolution here, a linear layer there
        elif name == 'decoder.fuse.0.weight':
            weight = torch.cat(weight.chunk(4, dim=1)[::-1], dim=1)  # transformers joins the four stages in reverse
        for pattern, replacement in RENAMES:
            name = re.sub(pattern, replacement, name)
        converted[name] = weight.contiguous()
    return converted


@torch.no_grad()
def transformers_export(params):
    state_dict = torch.load(params.weight, map_location='cpu', weights_only=True)
    model = SegFormer(len(LABELS), variant=params.model)
    model.load_state_dict(state_dict)
    model.eval()

    config = SegformerConfig(
        hidden_sizes=list(CONFIGS[params.model]['embed_dims']),
        depths=list(CONFIGS[params.model]['depths']),
        decoder_hidden_size=CONFIGS[params.model]['decoder_dim'],
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    exported, info = SegformerForSemanticSegmentation.from_pretrained(
        None, config=config, state_dict=convert(state_dict), output_loading_info=True
    )
    if info['missing_keys'] or info['unexpected_keys'] or info['mismatched_keys']:
        raise RuntimeError(f'Some layers do not match: {info}')

    # The scores must stay the same
    x = torch.randn(1, 3, 512, 512, generator=torch.Generator().manual_seed(0))
    scores = F.interpolate(exported.eval()(x).logits, size=(512, 512), mode='bilinear', align_corners=False)
    difference = (scores - model(x)).abs().max().item()
    if difference > 0.1:
        raise RuntimeError(f'The converted model gives different scores, by up to {difference:.3f}')

    output_path = params.weight.replace('.pt', '')
    exported.save_pretrained(output_path)
    SegformerImageProcessor(size={'height': 512, 'width': 512}).save_pretrained(output_path)
    print(f'Saved to {output_path}, scores differ by at most {difference:.4f}')


def parse_args():
    parser = argparse.ArgumentParser(description='Convert a SegFormer face parsing model to transformers')
    parser.add_argument(
        '--model',
        type=str,
        default='segformer_b0',
        choices=list(CONFIGS),
        help='model name, i.e segformer_b0, segformer_b1, segformer_b2',
    )
    parser.add_argument(
        '--weight', type=str, default='./weights/segformer_b0.pt', help='path to the trained weights of --model'
    )

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    transformers_export(params=args)
