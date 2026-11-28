#!/usr/bin/env python
"""Evaluate every saved checkpoint of one tuning run on its validation split."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


parser = argparse.ArgumentParser()
parser.add_argument('--result-dir', required=True)
parser.add_argument('--python-bin', default=sys.executable)
args = parser.parse_args()

repo_dir = Path(__file__).resolve().parent.parent
result_dir = Path(args.result_dir).resolve()
experiment = json.loads((result_dir / 'experiment.json').read_text())
checkpoint = Path(experiment['model']['checkpoint'])
model_dir = checkpoint.parent
session = int(experiment['model']['session'])
total_epochs = int(experiment['training']['total_epochs'])
dataset = experiment['data']['test_dataset']
backbone = experiment['model']['backbone']

data_dir = repo_dir / 'data'
try:
    load_dir = model_dir.parents[1].relative_to(data_dir)
except ValueError:
    raise SystemExit('Checkpoint must be located below the repository data directory.')

history = []
validation_root = result_dir / 'epoch_validation'
validation_root.mkdir(exist_ok=True)

for epoch in range(1, total_epochs + 1):
    epoch_checkpoint = model_dir / ('frcnn_%d_%d.pth' % (session, epoch))
    if not epoch_checkpoint.exists():
        print('Skipping missing checkpoint:', epoch_checkpoint)
        continue

    epoch_dir = validation_root / ('epoch_%02d' % epoch)
    epoch_dir.mkdir(exist_ok=True)
    log_path = epoch_dir / 'val.log'
    command = [
        args.python_bin, 'run.py', 'test',
        '--net', backbone,
        '--dataset', dataset,
        '--session', str(session),
        '--epoch', str(epoch),
        '--load_dir', str(load_dir),
        '--cuda',
        '--add_params',
        'color_mode=RGB',
        'image_range=1',
        'mean=[0.485,0.456,0.406]',
        'std=[0.229,0.224,0.225]',
        'result_dir=' + str(epoch_dir),
    ]
    print('\nEvaluating epoch %d/%d' % (epoch, total_epochs), flush=True)
    with log_path.open('w') as log:
        process = subprocess.Popen(
            command,
            cwd=str(repo_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return_code = process.wait()
    metrics_path = epoch_dir / 'metrics.json'
    if return_code or not metrics_path.exists():
        raise SystemExit('Validation failed at epoch %d.' % epoch)

    metrics = json.loads(metrics_path.read_text())
    history.append({
        'epoch': epoch,
        'mean_ap': metrics['mean_ap'],
        'mean_ap_percent': metrics['mean_ap_percent'],
    })
    (result_dir / 'epoch_metrics.json').write_text(
        json.dumps(history, indent=2) + '\n')

print('Saved epoch-wise metrics:', result_dir / 'epoch_metrics.json')
