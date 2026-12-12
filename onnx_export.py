# Copyright 2024-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse

import torch

from models import MODELS, build_model


def torch2onnx_export(params):
    num_classes = 19

    model = build_model(params.model, num_classes)
    model.load_state_dict(torch.load(params.weight, map_location='cpu'))
    model.eval()

    onnx_model_path = params.weight.replace('.pt', '.onnx')

    dummy_input = torch.randn(1, 3, 512, 512, requires_grad=True)

    # Export the model to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        onnx_model_path,
        export_params=True,
        opset_version=20,  # the ONNX version to export the model to
        external_data=False,  # keep the weights inside the .onnx file
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},  # variable length axes
            'output': {0: 'batch_size'},
        },
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Export a face parsing model to ONNX')
    parser.add_argument(
        '--model',
        type=str,
        default='resnet18',
        choices=MODELS,
        help='model name, i.e resnet18, resnet34, segformer_b0, segformer_b1, segformer_b2',
    )
    parser.add_argument(
        '--weight', type=str, default='./weights/resnet18_v2.pt', help='path to the trained weights of --model'
    )

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    torch2onnx_export(params=args)
