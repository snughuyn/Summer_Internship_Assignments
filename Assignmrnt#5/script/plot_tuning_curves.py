#!/usr/bin/env python
"""Create loss and validation-mAP plots in tuning result directories."""

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HEADER_RE = re.compile(
    r'\[session \d+\]\[epoch\s+(\d+)/\s*(\d+)\]\[iter\s+(\d+)/(\d+)\]')
LOSS_RE = re.compile(r'^loss:\s+([0-9.eE+-]+), learning rate:\s+([0-9.eE+-]+)')
COMPONENT_RE = re.compile(
    r'^rpn_cls:\s+([0-9.eE+-]+), rpn_box:\s+([0-9.eE+-]+), '
    r'rcnn_cls:\s+([0-9.eE+-]+), rcnn_box\s+([0-9.eE+-]+)')


def parse_train_log(path):
    records = []
    pending = None
    with path.open(errors='replace') as stream:
        for raw_line in stream:
            line = raw_line.strip()
            match = HEADER_RE.search(line)
            if match:
                epoch, total_epochs, iteration, total_iterations = map(
                    int, match.groups())
                pending = {
                    'epoch': epoch,
                    'total_epochs': total_epochs,
                    'iteration': iteration,
                    'total_iterations': total_iterations,
                }
                continue
            if pending is None:
                continue
            match = LOSS_RE.match(line)
            if match:
                pending['loss'] = float(match.group(1))
                pending['learning_rate'] = float(match.group(2))
                continue
            match = COMPONENT_RE.match(line)
            if match and 'loss' in pending:
                pending.update(dict(zip(
                    ('rpn_cls', 'rpn_box', 'rcnn_cls', 'rcnn_box'),
                    map(float, match.groups()),
                )))
                pending['progress_epoch'] = (
                    pending['epoch']
                    + pending['iteration'] / max(pending['total_iterations'], 1)
                )
                records.append(pending)
                pending = None
    return records


def load_validation_points(result_dir):
    history_path = result_dir / 'epoch_metrics.json'
    if history_path.exists():
        history = json.loads(history_path.read_text())
        return [
            (int(item['epoch']), float(item['mean_ap_percent']))
            for item in history
        ], True

    metrics_path = result_dir / 'metrics.json'
    experiment_path = result_dir / 'experiment.json'
    if metrics_path.exists() and experiment_path.exists():
        metrics = json.loads(metrics_path.read_text())
        experiment = json.loads(experiment_path.read_text())
        return [(
            int(experiment['model']['epoch']),
            float(metrics['mean_ap_percent']),
        )], False
    return [], False


def plot_result_dir(result_dir):
    train_log = result_dir / 'train.log'
    if not train_log.exists():
        return False
    records = parse_train_log(train_log)
    if not records:
        return False

    validation, has_history = load_validation_points(result_dir)
    x = np.array([r['progress_epoch'] for r in records])

    figure, axes = plt.subplots(2, 1, figsize=(11, 9), constrained_layout=True)
    axes[0].plot(x, [r['loss'] for r in records],
                 color='#1f77b4', linewidth=1.4, label='Total train loss')
    for key, label, color in (
        ('rpn_cls', 'RPN classification', '#ff7f0e'),
        ('rpn_box', 'RPN box', '#2ca02c'),
        ('rcnn_cls', 'RCNN classification', '#d62728'),
        ('rcnn_box', 'RCNN box', '#9467bd'),
    ):
        axes[0].plot(x, [r[key] for r in records], color=color,
                     linewidth=0.75, alpha=0.45, label=label)
    axes[0].set_title('Training loss (logged interval averages)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=8)

    if validation:
        vx, vy = zip(*validation)
        axes[1].plot(vx, vy, marker='o', color='#2ca02c', linewidth=1.8)
        for epoch, score in validation:
            axes[1].annotate(
                '%.3f%%' % score, (epoch, score),
                textcoords='offset points', xytext=(0, 8), ha='center')
        if not has_history:
            axes[1].text(
                0.01, 0.05,
                'Only the final checkpoint was evaluated; this is not an '
                'epoch-wise validation curve.',
                transform=axes[1].transAxes, color='#b22222', fontsize=9)
    else:
        axes[1].text(0.5, 0.5, 'No validation metrics found',
                     transform=axes[1].transAxes, ha='center')
    axes[1].set_title('Validation VOC2007 mAP@0.5')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('mAP (%)')
    axes[1].grid(alpha=0.25)

    title = result_dir.name
    experiment_path = result_dir / 'experiment.json'
    if experiment_path.exists():
        experiment = json.loads(experiment_path.read_text())
        training = experiment['training']
        title += (
            '\nLR={learning_rate:g}, decay={lr_decay_step}/{lr_decay_gamma:g}, '
            'batch={batch_size}, epochs={total_epochs}'
        ).format(**training)
    figure.suptitle(title, fontsize=12)
    figure.savefig(result_dir / 'training_curves.png', dpi=160)
    plt.close(figure)

    summary = {
        'training_log_points': records,
        'validation_points': [
            {'epoch': epoch, 'mean_ap_percent': score}
            for epoch, score in validation
        ],
        'has_epoch_wise_validation': has_history,
    }
    (result_dir / 'training_curves.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n')
    return True


parser = argparse.ArgumentParser()
parser.add_argument('--root', default='results/tuning')
args = parser.parse_args()

root = Path(args.root)
count = 0
for directory in sorted(path for path in root.iterdir() if path.is_dir()):
    if plot_result_dir(directory):
        print('Saved:', directory / 'training_curves.png')
        count += 1
print('Plotted %d experiment(s).' % count)
