# Copyright 2024-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Evaluate a CelebAMask-HQ model on LaPa (https://github.com/JDAI-CV/lapa-dataset), which it was not trained on"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from inference import load_model, prepare_image
from models import MODELS

LAPA_CLASSES = ['background', 'skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye', 'nose', 'u_lip', 'mouth', 'l_lip', 'hair']

# Our 19 classes onto LaPa's 11: LaPa labels ears and the face behind glasses as skin, and earrings, neck, necklace,
# cloth and hat as background. LaPa's left and right are the viewer's and ours the person's, so they are swapped.
CELEBA_TO_LAPA = [0, 1, 3, 2, 5, 4, 1, 1, 1, 0, 6, 8, 7, 9, 0, 0, 0, 10, 0]

# LaPa labels only the main face in a photo and draws skin and hair by its own rules (ears are skin, the neck is not),
# so only the inner face parts are scored: brows, eyes, nose, lips and mouth
EVAL_CLASSES = [2, 3, 4, 5, 6, 7, 8, 9]


@torch.no_grad()
def evaluate(params: argparse.Namespace) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(params.model, 19, params.weight, device)
    mapping = torch.tensor(CELEBA_TO_LAPA, device=device)

    image_dir = os.path.join(params.data_root, params.split, 'images')
    label_dir = os.path.join(params.data_root, params.split, 'labels')
    confusion = torch.zeros(11 * 11, dtype=torch.long, device=device)
    for name in tqdm(sorted(os.listdir(image_dir)), desc=f'LaPa {params.split}'):
        image = Image.open(os.path.join(image_dir, name)).convert('RGB')
        label = np.array(Image.open(os.path.join(label_dir, os.path.splitext(name)[0] + '.png')))
        label = torch.from_numpy(label).long().to(device)

        output = model(prepare_image(image).to(device))
        if isinstance(output, tuple):  # BiSeNet
            output = output[0]
        output = F.interpolate(output, size=label.shape, mode='bilinear', align_corners=False)
        prediction = mapping[output[0].argmax(0)]
        confusion += torch.bincount(prediction.flatten() * 11 + label.flatten(), minlength=11 * 11)

    confusion = confusion.view(11, 11).double().cpu()  # rows: prediction, columns: label
    tp = confusion.diag()
    area = confusion.sum(0) + confusion.sum(1)
    f1 = 2 * tp / area * 100
    iou = tp / (area - tp) * 100
    for c in EVAL_CLASSES:
        print(f'{LAPA_CLASSES[c]:8s} F1 {f1[c]:5.1f}  IoU {iou[c]:5.1f}')
    print(f'{"mean":8s} F1 {f1[EVAL_CLASSES].mean():5.1f}  IoU {iou[EVAL_CLASSES].mean():5.1f}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Face parsing evaluation on LaPa')
    parser.add_argument('--model', type=str, default='resnet18', choices=MODELS, help='model name')
    parser.add_argument('--weight', type=str, default='./weights/resnet18_v2.pt', help='path to the trained weights')
    parser.add_argument('--data-root', type=str, required=True, help='LaPa folder with train/, val/ and test/')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'], help='LaPa split')
    return parser.parse_args()


if __name__ == '__main__':
    evaluate(parse_args())
