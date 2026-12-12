"""
03_train.py
===========
Run after 01_make_splits.py and 02_make_corruptions.py.

Trains all 110 models in the experiment matrix:
  5 races × 5 augmentation levels × 2 tasks × (1 or 3 seeds)

Skips any run whose checkpoint already exists on Drive,
so you can safely re-run after an interrupted session.

Usage on Colab:
    !python 03_train.py                       # run everything
    !python 03_train.py --task gender         # gender task only
    !python 03_train.py --task age            # age task only
    !python 03_train.py --aug A3 --aug A4     # specific aug levels
    !python 03_train.py --race White --race Black
"""

import os, argparse
import torch
from torch.utils.data import DataLoader

# TPU support
try:
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
    USE_TPU = True
    print(f'Using TPU: {device}')
except ImportError:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_TPU = False
    print(f'Using device: {device}')

from config import (
    RACES, AUG_LEVELS, AUG_SEEDS, TASKS,
    CHECKPOINTS_DIR, BATCH_SIZE, ckpt_path
)
from augmentations import get_train_transform, get_eval_transform
from dataset import FairFaceDataset
from trainer import train_model

os.makedirs(CHECKPOINTS_DIR, exist_ok=True)


def get_loaders(task, race, aug_level):
    train_ds = FairFaceDataset(
        race=race, split='train', task=task,
        transform=get_train_transform(aug_level)
    )
    val_ds = FairFaceDataset(
        race=race, split='val', task=task,
        transform=get_eval_transform()
    )

    # TPU works best with drop_last=True to keep batch sizes uniform
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=2, pin_memory=not USE_TPU,
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=not USE_TPU
    )
    return train_loader, val_loader


def run_experiment(task, race, aug_level, seed, num_classes):
    save_path = ckpt_path(task, race, aug_level, seed)

    if os.path.exists(save_path):
        print(f'  SKIP (checkpoint exists): '
              f'{task} | {race} | {aug_level} | seed {seed}')
        return

    train_loader, val_loader = get_loaders(task, race, aug_level)
    train_model(
        task=task, race=race, aug_level=aug_level, seed=seed,
        num_classes=num_classes,
        train_loader=train_loader, val_loader=val_loader,
        device=device
    )

    # TPU: sync after each run
    if USE_TPU:
        xm.mark_step()


def main(args):
    tasks      = args.task  if args.task  else list(TASKS.keys())
    aug_levels = args.aug   if args.aug   else AUG_LEVELS
    races      = args.race  if args.race  else RACES

    # Build the full run list
    runs = []
    for task in tasks:
        num_classes = TASKS[task]['num_classes']
        for race in races:
            for aug in aug_levels:
                for seed in AUG_SEEDS[aug]:
                    runs.append((task, race, aug, seed, num_classes))

    total = len(runs)
    print(f'\nExperiment matrix: {total} runs to execute')
    print(f'Tasks: {tasks}')
    print(f'Races: {races}')
    print(f'Aug levels: {aug_levels}\n')

    for i, (task, race, aug, seed, nc) in enumerate(runs, 1):
        print(f'[{i}/{total}]', end=' ')
        run_experiment(task, race, aug, seed, nc)

    print('\n✓ Training complete. Run 04_evaluate.py next.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', action='append',
                        choices=list(TASKS.keys()),
                        help='Task(s) to run. Default: all.')
    parser.add_argument('--aug', action='append',
                        choices=AUG_LEVELS,
                        help='Aug level(s) to run. Default: all.')
    parser.add_argument('--race', action='append',
                        choices=RACES,
                        help='Race(s) to run. Default: all.')
    args = parser.parse_args()
    main(args)
