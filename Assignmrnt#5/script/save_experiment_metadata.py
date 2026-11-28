#!/usr/bin/env python
"""Save settings and environment details for the VOC baseline experiment."""

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess

import torch
import torchvision


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--pretrained', required=True)
parser.add_argument('--session', required=True, type=int)
parser.add_argument('--epoch', required=True, type=int)
parser.add_argument('--device', required=True)
parser.add_argument('--train-dataset', default='voc_2007_trainval')
parser.add_argument('--test-dataset', default='voc_2007_test')
parser.add_argument('--batch-size', default=2, type=int)
parser.add_argument('--total-epochs', default=8, type=int)
parser.add_argument('--learning-rate', default=0.001, type=float)
parser.add_argument('--lr-decay-step', default=5, type=int)
parser.add_argument('--lr-decay-gamma', default=0.1, type=float)
parser.add_argument('--trial-name', default='baseline')
parser.add_argument('--varied-parameter', default='none')
parser.add_argument('--seed', default=None, type=int)
parser.add_argument('--num-workers', default=0, type=int)
args = parser.parse_args()

metadata = {
    'created_at': datetime.datetime.utcnow().isoformat() + 'Z',
    'git_commit': git_commit(),
    'trial_name': args.trial_name,
    'varied_parameter': args.varied_parameter,
    'random_seed': args.seed,
    'model': {
        'backbone': 'resnet18',
        'checkpoint': os.path.abspath(args.checkpoint),
        'checkpoint_sha256': sha256(args.checkpoint),
        'pretrained_weights': os.path.abspath(args.pretrained),
        'pretrained_weights_sha256': sha256(args.pretrained),
        'session': args.session,
        'epoch': args.epoch,
        'class_agnostic_bbox_regression': False,
    },
    'data': {
        'train_dataset': args.train_dataset,
        'test_dataset': args.test_dataset,
        'color_mode': 'RGB',
        'image_range': 1,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
        'horizontal_flip_training': True,
    },
    'training': {
        'batch_size': args.batch_size,
        'total_epochs': args.total_epochs,
        'optimizer': 'SGD',
        'learning_rate': args.learning_rate,
        'lr_decay_step': args.lr_decay_step,
        'lr_decay_gamma': args.lr_decay_gamma,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'data_loader_workers': args.num_workers,
        'pin_memory': True,
    },
    'inference': {
        'score_threshold': 0.05,
        'nms_threshold': 0.3,
        'max_detections_per_image': 100,
        'evaluation_metric': 'VOC2007 11-point AP at IoU=0.5',
        'cuda_visible_devices': args.device,
    },
    'environment': {
        'python': platform.python_version(),
        'pytorch': torch.__version__,
        'torchvision': torchvision.__version__,
        'cuda_runtime': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
    },
}

os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
with open(args.output, 'w') as stream:
    json.dump(metadata, stream, indent=2, sort_keys=True)
    stream.write('\n')
