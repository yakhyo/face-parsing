# Copyright 2024-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import PolynomialLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import get_config
from models import MODELS, build_model
from utils.common import init_distributed_mode, reduce_tensor, save_on_master
from utils.dataset import CelebAMaskHQ
from utils.loss import OhemLossWrapper
from utils.transform import TrainTransform

logger = logging.getLogger('train')


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description='Argument Parser for Training Configuration')

    parser.add_argument(
        '--backbone', type=str, default='resnet18', choices=MODELS, help='Model to train, with its recipe in config.py'
    )
    parser.add_argument(
        '--data-root', type=str, default='/mnt/d/Datasets/CelebAMask-HQ/', help='Root directory of the dataset'
    )
    parser.add_argument('--num-workers', type=int, default=12, help='Number of workers for data loading')

    # Override the config
    parser.add_argument('--batch-size', type=int, default=None, help="Batch size over all GPUs, default: the config's")
    parser.add_argument('--epochs', type=int, default=None, help="Number of epochs, default: the config's")
    parser.add_argument('--lr-start', type=float, default=None, help="Initial learning rate, default: the config's")

    # Train loop
    parser.add_argument('--print-freq', type=int, default=50, help='Print frequency during training')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--output-dir', type=str, default='./runs', help='Folder for checkpoints and the final model')
    parser.add_argument(
        '--init-weights', type=str, default=None, help='Start from these model weights (.pt), e.g. to fine-tune'
    )

    args = parser.parse_args()
    return args


def random_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def add_weight_decay(model, weight_decay=1e-5):
    """Applying weight decay to only weights, not biases"""
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith('.bias') or isinstance(param, nn.BatchNorm2d) or 'bn' in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [{'params': no_decay, 'weight_decay': 0.0}, {'params': decay, 'weight_decay': weight_decay}]


def setup_logging(output_dir):
    """Log to the console and to output_dir/train.log"""
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(output_dir, 'train.log'))):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def train_one_epoch(model, criterion, optimizer, data_loader, lr_scheduler, device, epoch, print_freq, scaler=None):
    model.train()
    batch_loss = []
    for batch_idx, (image, target) in enumerate(data_loader):
        start_time = time.time()
        image = image.to(device)
        target = target.to(device)

        with torch.amp.autocast('cuda', enabled=scaler is not None):
            output = model(image)
            loss = criterion(output, target)

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        lr_scheduler.step()
        loss = reduce_tensor(loss.detach())
        batch_loss.append(loss.item())

        if (batch_idx + 1) % print_freq == 0:
            lr = optimizer.param_groups[0]['lr']
            logger.info(
                f'Train: [{epoch:>3d}][{batch_idx + 1:>4d}/{len(data_loader)}] '
                f'Loss: {loss.item():.4f}  '
                f'Time: {(time.time() - start_time):.3f}s '
                f'LR: {lr:.7f} '
            )
    logger.info(f'Avg batch loss: {np.mean(batch_loss):.7f}')


def main(params):
    init_distributed_mode(params)
    os.makedirs(params.output_dir, exist_ok=True)
    ckpt_path = os.path.join(params.output_dir, f'{params.backbone}.ckpt')
    final_path = os.path.join(params.output_dir, f'{params.backbone}.pt')
    if os.path.exists(final_path) and not params.resume:
        raise SystemExit(f'{final_path} already exists, choose another --output-dir so it is not overwritten')

    cfg = dict(get_config(params.backbone))
    cfg['batch_size'] = params.batch_size or cfg['batch_size']
    cfg['epochs'] = params.epochs or cfg['epochs']
    cfg['lr'] = params.lr_start or cfg['lr']

    if params.rank == 0:
        setup_logging(params.output_dir)
    logger.info(f'Arguments: {vars(params)}')
    logger.info(f'Config: {cfg}')

    random_seed(42 + params.rank)  # different augmentation per GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    images_dir = os.path.join(params.data_root, 'CelebA-HQ-img')
    labels_dir = os.path.join(params.data_root, 'mask')

    dataset = CelebAMaskHQ(images_dir, labels_dir, transform=TrainTransform(image_size=cfg['image_size']))
    batch_size = cfg['batch_size'] // params.world_size
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if params.distributed else None
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=params.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # model
    model = build_model(params.backbone, cfg['num_classes'], pretrained=not (params.init_weights or params.resume))
    if params.init_weights:
        model.load_state_dict(torch.load(params.init_weights, map_location='cpu', weights_only=True))
    if params.distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.to(device)

    n_min = batch_size * cfg['image_size'][0] * cfg['image_size'][1] // 16
    criterion = OhemLossWrapper(thresh=cfg['score_thres'], min_kept=n_min)

    # optimizer
    if cfg['optimizer'] == 'adamw':  # SegFormer: AdamW with the decoder at a higher learning rate
        parameters = add_weight_decay(model.encoder, cfg['weight_decay'])
        decoder = add_weight_decay(model.decoder, cfg['weight_decay'])
        parameters += [{**group, 'lr': cfg['lr'] * cfg['decoder_lr_mult']} for group in decoder]
        optimizer = torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    else:
        parameters = add_weight_decay(model, cfg['weight_decay'])
        optimizer = torch.optim.SGD(
            parameters, lr=cfg['lr'], momentum=cfg['momentum'], weight_decay=cfg['weight_decay']
        )

    iters_per_epoch = len(data_loader)
    lr_scheduler = PolynomialLR(optimizer, total_iters=iters_per_epoch * cfg['epochs'], power=cfg['power'])
    start_epoch = 0
    if params.resume:
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint['epoch'] + 1

    model_without_ddp = model
    if params.distributed:
        model = DistributedDataParallel(model, device_ids=[params.local_rank])

    for epoch in range(start_epoch, cfg['epochs']):
        if params.distributed:
            sampler.set_epoch(epoch)
        train_one_epoch(
            model, criterion, optimizer, data_loader, lr_scheduler, device, epoch, params.print_freq, scaler=None
        )

        ckpt = {
            'model': model_without_ddp.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'epoch': epoch,
        }
        save_on_master(ckpt, ckpt_path)

    #  save final model
    save_on_master(model_without_ddp.state_dict(), final_path)
    if params.distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    args = parse_args()
    main(args)
 