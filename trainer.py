"""
trainer.py
==========
Core training and evaluation logic.

build_model()     — creates a pretrained ResNet-18 with the right head
train_one_epoch() — single epoch training loop
evaluate()        — accuracy + macro-F1 on any DataLoader
train_model()     — full training run with early-stopping checkpoint
"""

import os, json, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import f1_score
import numpy as np

from config import (
    BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY,
    LOGS_DIR, ckpt_path, ckpt_name
)


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, device):
    """ResNet-18 with ImageNet pretrained weights, final FC replaced."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds      = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    """
    Returns accuracy and macro-F1.
    """
    model.eval()
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs   = imgs.to(device)
        preds  = model(imgs).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = (all_preds == all_labels).mean()
    macro_f1 = f1_score(all_labels, all_preds,
                        average='macro',
                        labels=list(range(num_classes)),
                        zero_division=0)
    return float(accuracy), float(macro_f1)


# ── Full training run ─────────────────────────────────────────────────────────

def train_model(task, race, aug_level, seed, num_classes,
                train_loader, val_loader, device):
    """
    Trains a model for the given configuration.

    Returns the path to the best checkpoint.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)

    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    model     = build_model(num_classes, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    best_val_acc  = 0.0
    best_epoch    = 0
    save_path     = ckpt_path(task, race, aug_level, seed)
    run_name      = ckpt_name(task, race, aug_level, seed)
    log_path      = os.path.join(LOGS_DIR, f'{run_name}.json')

    history = []
    print(f'\n── Training: {run_name}')
    print(f'   Device: {device} | Epochs: {EPOCHS} | LR: {LR}')

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_acc, val_f1 = evaluate(model, val_loader, device, num_classes)
        scheduler.step()
        elapsed = time.time() - t0

        row = {
            'epoch':      epoch,
            'train_loss': round(train_loss, 4),
            'train_acc':  round(train_acc,  4),
            'val_acc':    round(val_acc,    4),
            'val_f1':     round(val_f1,     4),
            'elapsed_s':  round(elapsed,    1),
        }
        history.append(row)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            torch.save(model.state_dict(), save_path)

        print(f'  Ep {epoch:02d}/{EPOCHS} | '
              f'loss {train_loss:.4f} | '
              f'train {train_acc:.3f} | '
              f'val {val_acc:.3f} | '
              f'best {best_val_acc:.3f} (ep {best_epoch}) | '
              f'{elapsed:.0f}s')

    # Save training log
    log = {
        'run':          run_name,
        'task':         task,
        'race':         race,
        'aug_level':    aug_level,
        'seed':         seed,
        'num_classes':  num_classes,
        'best_val_acc': round(best_val_acc, 4),
        'best_epoch':   best_epoch,
        'history':      history,
    }
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)

    print(f'  ✓ Best val acc: {best_val_acc:.4f} at epoch {best_epoch}')
    print(f'  Checkpoint → {save_path}')
    return save_path
