"""
augmentations.py
================
Defines all five augmentation regimes (A0–A4) as torchvision
transform pipelines.

Each function returns a transform applied to TRAINING images only.
Validation and test images always use get_eval_transform().
"""

from torchvision import transforms
from config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_eval_transform():
    """
    Used for validation, clean test, and corrupted test images.
    No augmentation — only resize, centre-crop, and normalise.
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_train_transform(aug_level: str):
    """
    Returns the training transform for the given augmentation level.

    Parameters
    ----------
    aug_level : str
        One of 'A0', 'A1', 'A2', 'A3', 'A4'
    """
    builders = {
        'A0': _a0,
        'A1': _a1,
        'A2': _a2,
        'A3': _a3,
        'A4': _a4,
    }
    if aug_level not in builders:
        raise ValueError(f'Unknown augmentation level: {aug_level}. '
                         f'Must be one of {list(builders.keys())}')
    return builders[aug_level]()


# ── A0: Baseline — no augmentation ───────────────────────────────────────────
def _a0():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ── A1: Mild ──────────────────────────────────────────────────────────────────
def _a1():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
        ),
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1,
        ),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ── A2: Moderate ─────────────────────────────────────────────────────────────
def _a2():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=12,
            translate=(0.10, 0.10),
        ),
        transforms.ColorJitter(
            brightness=0.25,
            contrast=0.25,
            saturation=0.25,
        ),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))
        ], p=0.35),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ── A3: Strong — RandAugment M=9 ─────────────────────────────────────────────
def _a3():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
        ),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(
            p=0.25,
            scale=(0.02, 0.2),
            ratio=(0.3, 3.3),
        ),
    ])


# ── A4: Strong — RandAugment M=12 ────────────────────────────────────────────
def _a4():
    """
    Identical pipeline to A3 with magnitude raised from 9 → 12.
    This isolates the effect of RandAugment magnitude alone.
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandAugment(num_ops=2, magnitude=12),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
        ),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(
            p=0.25,
            scale=(0.02, 0.2),
            ratio=(0.3, 3.3),
        ),
    ])
