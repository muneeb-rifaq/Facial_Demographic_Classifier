"""
01_make_splits.py
=================
Run ONCE before any training.

Generates stratified per-race splits (train / val / test) and saves
them as CSV files in BASE_DIR/splits/.

Every model in the experiment reads the same split files, so the
only variable between runs is the augmentation strategy.
"""

import os, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from config import (
    TRAIN_CSV, VAL_CSV, IMAGE_DIR,
    RACES, AGE_BIN_MAP, SPLITS_DIR,
    TRAIN_SIZE, VAL_SIZE, TEST_SIZE, SPLIT_SEED
)

os.makedirs(SPLITS_DIR, exist_ok=True)
np.random.seed(SPLIT_SEED)


def load_and_prepare(csv_path, split_name):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Map FairFace age brackets → 4-class bins
    df['age_bin'] = df['age'].map(AGE_BIN_MAP)

    # Map gender to int
    df['gender_int'] = (df['gender'] == 'Male').astype(int)

    # Build absolute image path.
    # The FairFace CSV 'file' column already contains a relative path
    # such as 'train/65343.jpg' or 'val/00001.jpg' — join it directly
    # with IMAGE_DIR (the unzipped folder root), not just the basename.
    df['filepath'] = df['file'].apply(
        lambda f: os.path.join(IMAGE_DIR, f.replace('\\', '/'))
    )

    df['fairface_split'] = split_name

    # Sanity-check: verify the first resolved path actually exists.
    # Catches IMAGE_DIR mismatches before we do any splitting.
    first_path = df['filepath'].iloc[0]
    if not os.path.exists(first_path):
        raise FileNotFoundError(
            f'\nImage not found: {first_path}\n'
            f'Check that IMAGE_DIR in config.py points to the correct folder.\n'
            f'Expected structure: IMAGE_DIR/train/XXXXX.jpg and IMAGE_DIR/val/XXXXX.jpg\n'
            f'Current IMAGE_DIR: {IMAGE_DIR}'
        )

    return df


def stratify_label(df):
    """Combined gender+age_bin label for stratified splitting."""
    return df['gender_int'].astype(str) + '_' + df['age_bin'].astype(str)


def make_race_split(df_all, race):
    race_df = df_all[df_all['race'] == race].copy().reset_index(drop=True)
    print(f'\n── {race}: {len(race_df)} total images')

    total_needed = TRAIN_SIZE + VAL_SIZE + TEST_SIZE

    # Some races (e.g. Middle Eastern) have fewer images than the standard
    # total_needed. Use all available images with a reduced test size and
    # gender-only stratification (more robust for smaller racial groups).
    if len(race_df) < total_needed:
        actual_test = len(race_df) - TRAIN_SIZE - VAL_SIZE
        print(f'  ⚠ Only {len(race_df)} images available (need {total_needed}). '
              f'Using all images with test_size={actual_test} and gender-only stratification.')

        strat = race_df['gender_int'].astype(str)

        train_val, test = train_test_split(
            race_df, test_size=actual_test,
            stratify=strat, random_state=SPLIT_SEED
        )
        strat_tv = train_val['gender_int'].astype(str)
        train, val = train_test_split(
            train_val, test_size=VAL_SIZE,
            stratify=strat_tv, random_state=SPLIT_SEED
        )

    else:
        strat = stratify_label(race_df)

        # Sample the pool we need (stratified)
        pool, _ = train_test_split(
            race_df, train_size=total_needed,
            stratify=strat, random_state=SPLIT_SEED
        )

        strat_pool = stratify_label(pool)

        # First cut off the test set
        train_val, test = train_test_split(
            pool, test_size=TEST_SIZE,
            stratify=strat_pool, random_state=SPLIT_SEED
        )

        strat_tv = stratify_label(train_val)

        # Then cut val from the remainder
        train, val = train_test_split(
            train_val, test_size=VAL_SIZE,
            stratify=strat_tv, random_state=SPLIT_SEED
        )

    # Assign split labels
    train = train.copy(); train['split'] = 'train'
    val   = val.copy();   val['split']   = 'val'
    test  = test.copy();  test['split']  = 'test'

    combined = pd.concat([train, val, test], ignore_index=True)

    # Print distribution summary
    for sp, grp in combined.groupby('split'):
        g_counts = grp['gender'].value_counts().to_dict()
        a_counts = grp['age_bin'].value_counts().sort_index().to_dict()
        print(f'  {sp:5s}: {len(grp):5d} images | gender {g_counts} | age_bin {a_counts}')

    return combined


def main():
    print('Loading FairFace CSVs...')
    train_df = load_and_prepare(TRAIN_CSV, 'fairface_train')
    val_df   = load_and_prepare(VAL_CSV,   'fairface_val')
    df_all   = pd.concat([train_df, val_df], ignore_index=True)

    # Filter to our 5 races
    df_all = df_all[df_all['race'].isin(RACES)].copy()
    print(f'Total images across 5 races: {len(df_all)}')

    split_summary = {}

    for race in RACES:
        race_slug = race.lower().replace(' ', '_')
        split_df  = make_race_split(df_all, race)
        out_path  = os.path.join(SPLITS_DIR, f'{race_slug}_split.csv')
        split_df.to_csv(out_path, index=False)
        print(f'  Saved → {out_path}')

        # Check 0-9 bin has enough training images
        train_09 = ((split_df['split'] == 'train') &
                    (split_df['age_bin'] == 0)).sum()
        split_summary[race] = {'train_0_9_count': int(train_09)}
        if train_09 < 400:
            print(f'  ⚠ WARNING: {race} has only {train_09} train images '
                  f'in age bin 0–9 (threshold: 400). Consider adjusting bins.')

    # Save a summary JSON alongside splits
    summary_path = os.path.join(SPLITS_DIR, 'split_summary.json')
    with open(summary_path, 'w') as f:
        json.dump({
            'split_seed':  SPLIT_SEED,
            'train_size':  TRAIN_SIZE,
            'val_size':    VAL_SIZE,
            'test_size':   TEST_SIZE,
            'races':       RACES,
            'per_race':    split_summary,
        }, f, indent=2)

    print(f'\nSplit summary saved → {summary_path}')
    print('\n✓ All splits generated. Run 02_make_corruptions.py next.')


if __name__ == '__main__':
    main()
