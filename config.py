"""
config.py
=========
Single source of truth for all project constants.
Every other script imports from here — change something once, it
propagates everywhere.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
# BASE_DIR        = '/content/drive/MyDrive/fairface_project'
# DATA_DIR        = '/content/fairface_data'
# IMAGE_DIR       = DATA_DIR   # images live at DATA_DIR/train/ and DATA_DIR/val/
# TRAIN_CSV       = os.path.join(DATA_DIR, 'fairface_label_train.csv')
# VAL_CSV         = os.path.join(DATA_DIR, 'fairface_label_val.csv')

# SPLITS_DIR      = os.path.join(BASE_DIR, 'splits')
# CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints')
# CORRUPTED_DIR   = os.path.join(BASE_DIR, 'corrupted_cache')
# RESULTS_DIR     = os.path.join(BASE_DIR, 'results')
# LOGS_DIR        = os.path.join(BASE_DIR, 'logs')

BASE_DIR        = 'G:/My Drive/fairface_project'
DATA_DIR        = 'C:/fairface_data'
IMAGE_DIR       = DATA_DIR
TRAIN_CSV       = DATA_DIR + '/fairface_label_train.csv'
VAL_CSV         = DATA_DIR + '/fairface_label_val.csv'

SPLITS_DIR      = BASE_DIR + '/splits'
CHECKPOINTS_DIR = BASE_DIR + '/checkpoints'
CORRUPTED_DIR   = BASE_DIR + '/corrupted_cache'
RESULTS_DIR     = BASE_DIR + '/results'
LOGS_DIR        = BASE_DIR + '/logs'

# ── Dataset ───────────────────────────────────────────────────────────────────
RACES = ['White', 'Black', 'East Asian', 'Indian', 'Middle Eastern']

# FairFace age brackets → 4-class bins
AGE_BIN_MAP = {
    '0-2':   0,   # bin 0: 0-9
    '3-9':   0,
    '10-19': 1,   # bin 1: 10-29
    '20-29': 1,
    '30-39': 2,   # bin 2: 30-49
    '40-49': 2,
    '50-59': 3,   # bin 3: 50+
    '60-69': 3,
    'more than 70': 3,
}
AGE_BIN_LABELS  = ['0–9', '10–29', '30–49', '50+']
GENDER_LABELS   = ['Female', 'Male']

# Split sizes per race (fixed)
TRAIN_SIZE = 8000
VAL_SIZE   = 1000
TEST_SIZE  = 1500
SPLIT_SEED = 42

# ── Model & training ──────────────────────────────────────────────────────────
IMAGE_SIZE   = 224
BATCH_SIZE   = 64
# epochs changed to 15 from 30 to reduce training time
EPOCHS       = 30 
# EPOCHS       = 15
LR           = 3e-4
WEIGHT_DECAY = 1e-4

# ImageNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Augmentation regimes ──────────────────────────────────────────────────────
AUG_LEVELS = ['A0', 'A1', 'A2', 'A3', 'A4']

# Seeds: 3 seeds for A2/A3/A4, 1 seed for A0/A1
MULTI_SEEDS  = [42, 123, 7]
SINGLE_SEED  = [42]

AUG_SEEDS = {
    'A0': SINGLE_SEED,
    'A1': SINGLE_SEED,
    'A2': MULTI_SEEDS,
    'A3': MULTI_SEEDS,
    'A4': MULTI_SEEDS,
}

# ── Corruptions ───────────────────────────────────────────────────────────────
CORRUPTIONS = [
    'gaussian_noise',
    'shot_noise',
    'defocus_blur',
    'motion_blur',
    'brightness',
    'contrast',
    'jpeg_compression',
    'pixelate',
]
SEVERITIES = [1, 2, 3, 4, 5]

# ── Tasks ─────────────────────────────────────────────────────────────────────
TASKS = {
    'gender': {'num_classes': 2,  'labels': GENDER_LABELS},
    'age':    {'num_classes': 4,  'labels': AGE_BIN_LABELS},
}

# ── Checkpoint naming convention ──────────────────────────────────────────────
def ckpt_name(task, race, aug, seed):
    """e.g. gender_white_A2_seed42"""
    race_slug = race.lower().replace(' ', '_')
    return f'{task}_{race_slug}_{aug}_seed{seed}'

def ckpt_path(task, race, aug, seed):
    name = ckpt_name(task, race, aug, seed)
    return os.path.join(CHECKPOINTS_DIR, f'{name}.pt')
