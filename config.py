# Copyright 2024-2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

def get_config(name):
    configs = {
        'resnet18': cfg_resnet18,
        'resnet34': cfg_resnet34,
        'segformer_b0': cfg_segformer_b0,
        'segformer_b1': cfg_segformer_b1,
        'segformer_b2': cfg_segformer_b2,
    }
    return configs.get(name, None)


# BiSeNet with a ResNet18 backbone
cfg_resnet18 = {
    'name': 'resnet18',
    'num_classes': 19,
    'image_size': [448, 448],  # random crop
    'batch_size': 8,  # total over all GPUs
    'epochs': 100,
    'optimizer': 'sgd',
    'lr': 1e-2,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'power': 0.9,  # polynomial learning rate decay to 0 over all epochs
    'score_thres': 0.7,  # OHEM: pixels whose true class scores below this count as hard
}

# BiSeNet with a ResNet34 backbone
cfg_resnet34 = {
    'name': 'resnet34',
    'num_classes': 19,
    'image_size': [448, 448],
    'batch_size': 8,
    'epochs': 100,
    'optimizer': 'sgd',
    'lr': 1e-2,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'power': 0.9,
    'score_thres': 0.7,
}

# SegFormer-B0, recipe from the paper: AdamW, lr 6e-5, weight decay 0.01, decoder at 10x the lr
cfg_segformer_b0 = {
    'name': 'segformer_b0',
    'num_classes': 19,
    'image_size': [448, 448],
    'batch_size': 8,
    'epochs': 100,
    'optimizer': 'adamw',
    'lr': 6e-5,
    'decoder_lr_mult': 10,
    'weight_decay': 1e-2,
    'power': 0.9,
    'score_thres': 0.7,
}

# SegFormer-B1, same recipe as B0
cfg_segformer_b1 = {
    'name': 'segformer_b1',
    'num_classes': 19,
    'image_size': [448, 448],
    'batch_size': 8,
    'epochs': 100,
    'optimizer': 'adamw',
    'lr': 6e-5,
    'decoder_lr_mult': 10,
    'weight_decay': 1e-2,
    'power': 0.9,
    'score_thres': 0.7,
}

# SegFormer-B2, same recipe as B0
cfg_segformer_b2 = {
    'name': 'segformer_b2',
    'num_classes': 19,
    'image_size': [448, 448],
    'batch_size': 8,
    'epochs': 100,
    'optimizer': 'adamw',
    'lr': 6e-5,
    'decoder_lr_mult': 10,
    'weight_decay': 1e-2,
    'power': 0.9,
    'score_thres': 0.7,
}
