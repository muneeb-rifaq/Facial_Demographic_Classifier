"""
02_make_corruptions.py
======================
Run ONCE after 01_make_splits.py and before any training.

For each race × corruption × severity combination, loads the test
split images, applies the corruption, and saves them to disk.

Every model evaluation reads from these cached files — so all 110
models are evaluated on byte-identical corrupted images.

Output structure:
  corrupted_cache/
    white/
      gaussian_noise/
        severity_1/ <1500 .jpg files>
        severity_2/ ...
        ...
      shot_noise/
        ...
    black/
      ...
"""

import os, random
import numpy as np
import pandas as pd
from PIL import Image
from imagecorruptions import corrupt
from tqdm import tqdm
from config import (
    RACES, CORRUPTIONS, SEVERITIES,
    SPLITS_DIR, CORRUPTED_DIR, SPLIT_SEED
)

# Fix seeds for deterministic corruption generation
random.seed(SPLIT_SEED)
np.random.seed(SPLIT_SEED)

# Corruption-specific seeds (one per corruption type, deterministic)
CORRUPTION_SEEDS = {c: i * 1000 + SPLIT_SEED for i, c in enumerate(CORRUPTIONS)}


def load_image_rgb(path, size=224):
    """Load image as uint8 RGB numpy array sized to 224×224."""
    img = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def save_image(arr, path):
    """Save uint8 RGB numpy array as JPEG."""
    Image.fromarray(arr).save(path, format='JPEG', quality=95)


def make_corrupted_set(race, corruption, severity):
    race_slug   = race.lower().replace(' ', '_')
    out_dir     = os.path.join(CORRUPTED_DIR, race_slug,
                               corruption, f'severity_{severity}')
    done_flag   = os.path.join(out_dir, '.done')

    if os.path.exists(done_flag):
        return  # Already generated — skip

    os.makedirs(out_dir, exist_ok=True)

    # Load test split for this race
    split_csv = os.path.join(SPLITS_DIR, f'{race_slug}_split.csv')
    df        = pd.read_csv(split_csv)
    test_df   = df[df['split'] == 'test'].reset_index(drop=True)

    np.random.seed(CORRUPTION_SEEDS[corruption])

    for idx, row in test_df.iterrows():
        img_arr = load_image_rgb(row['filepath'])
        try:
            corrupted = corrupt(img_arr,
                                corruption_name=corruption,
                                severity=severity)
        except Exception as e:
            print(f'  ⚠ Corruption failed for {row["filepath"]}: {e}. '
                  f'Using original image.')
            corrupted = img_arr

        fname    = f'{idx:05d}.jpg'
        out_path = os.path.join(out_dir, fname)
        save_image(corrupted, out_path)

    # Write done flag so re-runs skip this combination
    with open(done_flag, 'w') as f:
        f.write('done')


def main():
    total = len(RACES) * len(CORRUPTIONS) * len(SEVERITIES)
    print(f'Generating corrupted test sets: '
          f'{len(RACES)} races × {len(CORRUPTIONS)} corruptions '
          f'× {len(SEVERITIES)} severities = {total} sets\n')

    with tqdm(total=total, unit='set') as pbar:
        for race in RACES:
            for corruption in CORRUPTIONS:
                for severity in SEVERITIES:
                    pbar.set_description(
                        f'{race[:6]:6s} | {corruption[:16]:16s} | sev {severity}'
                    )
                    make_corrupted_set(race, corruption, severity)
                    pbar.update(1)

    print('\n✓ All corrupted sets generated.')
    print('  Run 03_train.py next.')


if __name__ == '__main__':
    main()
