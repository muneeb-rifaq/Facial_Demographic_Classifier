"""
dataset.py
==========
PyTorch Dataset classes for FairFace.

FairFaceDataset   — loads images from the split CSVs (train / val / test).
CorruptedDataset  — loads pre-generated corrupted test images from disk.
"""

import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from config import SPLITS_DIR, CORRUPTED_DIR, AGE_BIN_MAP


class FairFaceDataset(Dataset):
    """
    Loads images from a race split CSV for a given split
    ('train', 'val', or 'test') and task ('gender' or 'age').

    Parameters
    ----------
    race       : str  — one of RACES in config.py
    split      : str  — 'train', 'val', or 'test'
    task       : str  — 'gender' or 'age'
    transform  : torchvision transform applied to each image
    """

    def __init__(self, race: str, split: str, task: str, transform=None):
        race_slug = race.lower().replace(' ', '_')
        csv_path  = os.path.join(SPLITS_DIR, f'{race_slug}_split.csv')

        df = pd.read_csv(csv_path)
        df = df[df['split'] == split].reset_index(drop=True)

        self.filepaths = df['filepath'].tolist()
        self.transform = transform

        if task == 'gender':
            self.labels = df['gender_int'].tolist()
        elif task == 'age':
            self.labels = df['age_bin'].tolist()
        else:
            raise ValueError(f'Unknown task: {task}')

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img   = Image.open(self.filepaths[idx]).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)


class CorruptedDataset(Dataset):
    """
    Loads pre-generated corrupted test images from disk.

    Images are loaded from:
      CORRUPTED_DIR/<race_slug>/<corruption>/severity_<severity>/

    Labels come from the original test split CSV.

    Parameters
    ----------
    race        : str — one of RACES
    corruption  : str — one of CORRUPTIONS in config.py
    severity    : int — 1 to 5
    task        : str — 'gender' or 'age'
    transform   : eval transform (no augmentation)
    """

    def __init__(self, race: str, corruption: str, severity: int,
                 task: str, transform=None):
        race_slug   = race.lower().replace(' ', '_')
        self.img_dir = os.path.join(
            CORRUPTED_DIR, race_slug, corruption, f'severity_{severity}'
        )

        # Load labels from the original test split
        csv_path = os.path.join(SPLITS_DIR, f'{race_slug}_split.csv')
        df       = pd.read_csv(csv_path)
        df       = df[df['split'] == 'test'].reset_index(drop=True)

        if task == 'gender':
            self.labels = df['gender_int'].tolist()
        elif task == 'age':
            self.labels = df['age_bin'].tolist()
        else:
            raise ValueError(f'Unknown task: {task}')

        # Corrupted images are named 00000.jpg, 00001.jpg, ...
        self.filenames = [f'{i:05d}.jpg' for i in range(len(df))]
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        path  = os.path.join(self.img_dir, self.filenames[idx])
        img   = Image.open(path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)
