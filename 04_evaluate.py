"""
04_evaluate.py
==============
Run after 03_train.py.

For every trained checkpoint:
  1. Evaluates on the clean test set  → accuracy, macro-F1
  2. Evaluates on each corrupted set  → per-corruption accuracy at each severity
  3. Computes mCA and robustness drop Δ
  4. Saves a per-run JSON result and an aggregated CSV

Usage:
    !python 04_evaluate.py                    # evaluate all checkpoints
    !python 04_evaluate.py --task gender      # gender only
"""

import os, json, argparse, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

try:
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
    USE_TPU = True
except ImportError:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_TPU = False

from config import (
    RACES, AUG_LEVELS, AUG_SEEDS, TASKS,
    CORRUPTIONS, SEVERITIES, RESULTS_DIR, BATCH_SIZE,
    ckpt_path, ckpt_name
)
from augmentations import get_eval_transform
from dataset import FairFaceDataset, CorruptedDataset
from trainer import build_model, evaluate

os.makedirs(RESULTS_DIR, exist_ok=True)

EVAL_SAMPLE_SIZE = 300  # images per test pass; set to None to use all 1500

# ── Total run count for progress display ─────────────────────────────────────
_total_runs = sum(
    len(AUG_SEEDS[aug])
    for aug in AUG_LEVELS
) * len(RACES) * len(TASKS)
_total_corruptions = len(CORRUPTIONS) * len(SEVERITIES)
_done_runs = 0


def _status(msg):
    """Overwrite the current terminal line with a live progress indicator."""
    print(f'\r  ⏳ {msg:<110s}', end='', flush=True)


def _clear():
    """Erase the status line before printing a permanent line."""
    print(f'\r{" " * 115}\r', end='', flush=True)


def load_checkpoint(task, race, aug, seed, num_classes):
    model = build_model(num_classes, device)
    path  = ckpt_path(task, race, aug, seed)
    if not os.path.exists(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def eval_clean(model, task, race, num_classes, run_label):
    n_label = f'{EVAL_SAMPLE_SIZE} imgs' if EVAL_SAMPLE_SIZE else 'all imgs'
    ''
    ''
    _status(f'{run_label} → clean test set ({n_label})...')
    ds = FairFaceDataset(race=race, split='test', task=task,
                         transform=get_eval_transform())
    if EVAL_SAMPLE_SIZE is not None and EVAL_SAMPLE_SIZE < len(ds):
        ds = torch.utils.data.Subset(ds, list(range(EVAL_SAMPLE_SIZE)))
    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2)
    acc, f1 = evaluate(model, loader, device, num_classes)
    return acc, f1


def eval_corrupted(model, task, race, num_classes, run_label):
    """
    Returns a dict:
      { corruption: { severity: accuracy } }
    """
    results  = {}
    cond_idx = 0
    for corruption in CORRUPTIONS:
        results[corruption] = {}
        for severity in SEVERITIES:
            cond_idx += 1
            _status(
                f'{run_label} → {corruption} '
                f'(sev {severity}/5) [{cond_idx}/{_total_corruptions}]'
            )
            ds = CorruptedDataset(race=race, corruption=corruption,
                                  severity=severity, task=task,
                                  transform=get_eval_transform())
            if EVAL_SAMPLE_SIZE is not None and EVAL_SAMPLE_SIZE < len(ds):
                ds = torch.utils.data.Subset(ds, list(range(EVAL_SAMPLE_SIZE)))
            loader = DataLoader(ds, batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=2)
            acc, _ = evaluate(model, loader, device, num_classes)
            results[corruption][severity] = round(acc, 4)
    return results


def compute_summary_metrics(clean_acc, corrupted_results):
    all_accs = []
    for corr_dict in corrupted_results.values():
        all_accs.extend(corr_dict.values())
    mca   = float(np.mean(all_accs))
    delta = clean_acc - mca
    return round(mca, 4), round(delta, 4)


def evaluate_run(task, race, aug, seed, num_classes):
    global _done_runs
    _done_runs += 1

    run_name  = ckpt_name(task, race, aug, seed)
    out_path  = os.path.join(RESULTS_DIR, f'{run_name}_results.json')
    run_label = f'[{_done_runs:3d}/{_total_runs}] {run_name}'

    if os.path.exists(out_path):
        _clear()
        print(f'[{_done_runs:3d}/{_total_runs}]  SKIP  {run_name}  (results already exist)', flush=True)
        with open(out_path) as f:
            return json.load(f)

    run_start = time.time()
    _status(f'{run_label} → loading checkpoint...')

    try:
        model = load_checkpoint(task, race, aug, seed, num_classes)
    except FileNotFoundError as e:
        _clear()
        print(f'[{_done_runs:3d}/{_total_runs}]  ✗ MISSING  {run_name}', flush=True)
        raise

    clean_acc, clean_f1   = eval_clean(model, task, race, num_classes, run_label)
    corrupted_results      = eval_corrupted(model, task, race, num_classes, run_label)
    mca, delta             = compute_summary_metrics(clean_acc, corrupted_results)

    result = {
        'run':              run_name,
        'task':             task,
        'race':             race,
        'aug_level':        aug,
        'seed':             seed,
        'clean_acc':        round(clean_acc, 4),
        'clean_macro_f1':   round(clean_f1,  4),
        'mca':              mca,
        'delta':            round(delta, 4),
        'corrupted':        corrupted_results,
    }

    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)

    elapsed = time.time() - run_start
    _clear()
    print(
        f'[{_done_runs:3d}/{_total_runs}] ✓  {run_name:<45s}'
        f'  Clean: {clean_acc:.1%}  mCA: {mca:.1%}  Δ: {delta:+.4f}'
        f'  ({elapsed:.1f}s)',
        flush=True
    )
    return result


def aggregate_results(all_results):
    """
    Aggregates multi-seed runs (mean ± std) and saves a summary CSV.
    Rows = (task, race, aug_level)
    Columns = clean_acc_mean, clean_acc_std, mca_mean, mca_std, delta_mean, etc.
    """
    rows = []
    for task in TASKS:
        for race in RACES:
            for aug in AUG_LEVELS:
                seeds   = AUG_SEEDS[aug]
                runs    = [r for r in all_results
                           if r['task'] == task
                           and r['race'] == race
                           and r['aug_level'] == aug]
                if not runs:
                    continue

                clean_accs = [r['clean_acc']      for r in runs]
                clean_f1s  = [r['clean_macro_f1'] for r in runs]
                mcas       = [r['mca']             for r in runs]
                deltas     = [r['delta']            for r in runs]

                row = {
                    'task':            task,
                    'race':            race,
                    'aug_level':       aug,
                    'n_seeds':         len(runs),
                    'clean_acc_mean':  round(np.mean(clean_accs), 4),
                    'clean_acc_std':   round(np.std(clean_accs),  4),
                    'clean_f1_mean':   round(np.mean(clean_f1s),  4),
                    'clean_f1_std':    round(np.std(clean_f1s),   4),
                    'mca_mean':        round(np.mean(mcas),        4),
                    'mca_std':         round(np.std(mcas),         4),
                    'delta_mean':      round(np.mean(deltas),      4),
                    'delta_std':       round(np.std(deltas),       4),
                }
                rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, 'summary.csv')
    df.to_csv(csv_path, index=False)
    print(f'\n✓ Summary CSV saved → {csv_path}', flush=True)
    return df


def main(args):
    tasks = args.task if args.task else list(TASKS.keys())
    all_results = []

    total_tasks = len(tasks)
    print(f'Device : {device}', flush=True)
    print(f'Tasks  : {tasks}', flush=True)
    print(f'Races  : {RACES}', flush=True)
    print(f'Results: {RESULTS_DIR}', flush=True)
    print('=' * 72, flush=True)

    global_start = time.time()

    for task in tasks:
        num_classes = TASKS[task]['num_classes']
        print(f'\n════ Task: {task} ({num_classes} classes) ════', flush=True)
        for race in RACES:
            print(f'\n── Race: {race}', flush=True)
            for aug in AUG_LEVELS:
                for seed in AUG_SEEDS[aug]:
                    try:
                        result = evaluate_run(task, race, aug, seed, num_classes)
                        all_results.append(result)
                    except FileNotFoundError as e:
                        print(f'  ⚠ {e}', flush=True)

    total_elapsed = time.time() - global_start
    evaluated = len(all_results)
    skipped   = sum(1 for r in all_results if 'skipped' in r)  # future-proof

    print(f'\n{"=" * 72}', flush=True)
    print(f'Evaluated: {evaluated}  |  Total elapsed: {total_elapsed:.1f}s', flush=True)

    summary_df = aggregate_results(all_results)
    print('\nTop results by mCA (mean):', flush=True)
    top = (summary_df
           .sort_values('mca_mean', ascending=False)
           .head(10)[['task','race','aug_level','clean_acc_mean','mca_mean','delta_mean']]
           .to_string(index=False))
    print(top, flush=True)
    print('\n✓ Evaluation complete. Run 05_analyse.py to generate plots.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', action='append',
                        choices=list(TASKS.keys()))
    args = parser.parse_args()
    main(args)