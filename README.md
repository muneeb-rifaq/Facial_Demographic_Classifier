# Augmentation Robustness Study — Run Guide

The project can be run in two ways:

- **Locally (VS Code + Google Drive for Desktop)** — see the next section.
- **Google Colab** — see "Step-by-step instructions (Colab)" further down.

Steps 1–5 (the Python scripts) are the same in both cases; only the setup differs.

## Project structure

```
fairface_project/
├── config.py               ← All constants (paths, races, splits, hyperparams)
├── augmentations.py        ← A0–A4 transform pipelines
├── dataset.py              ← PyTorch Dataset classes (clean + corrupted)
├── trainer.py              ← Build model, train loop, evaluate, checkpoint
├── requirements.txt        ← Python dependencies
├── 01_make_splits.py       ← Generate fixed per-race data splits
├── 02_make_corruptions.py  ← Pre-generate all 200 corrupted test sets
├── 03_train.py             ← Train all 110 models
├── 04_evaluate.py          ← Evaluate all models (clean + corrupted)
└── 05_analyse.py           ← Generate all result plots and tables
```

`config.py`, `augmentations.py`, `dataset.py` and `trainer.py` are **modules**:
you never run them directly, but the numbered scripts import them, so they must
stay in the same folder. Only the numbered scripts (01–05) are run.

> `fairface_project.zip` is an **older snapshot** of the code (it also contains
> a `00_setup.py` that is no longer used). Do not unzip it over the current
> files.

---

## Running locally (VS Code on Windows + Google Drive for Desktop)

### L1 — Install Python and dependencies

Use Python 3.10 or newer. From a terminal in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

If you have an NVIDIA GPU, install the CUDA build of PyTorch first, using the
command for your CUDA version from https://pytorch.org/get-started/locally/
(for example `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`).
Then install the rest:

```powershell
pip install -r requirements.txt
```

Without a GPU everything still runs on CPU, but training 110 models for 30
epochs will take days rather than hours (see "Run times" below).

In VS Code, pick this `.venv` as the interpreter (Ctrl+Shift+P →
"Python: Select Interpreter").

### L2 — Set up Google Drive for Desktop

Install [Google Drive for Desktop](https://www.google.com/drive/download/) and
sign in. It mounts your Drive as a drive letter, usually `G:`, with your files
under `G:/My Drive/`. Create the folder `G:/My Drive/fairface_project`.

All splits, checkpoints, logs, corrupted images and results are written there,
so they sync to Drive automatically.

### L3 — Download FairFace

Download these three files (the links are the same ones used in Colab Cell D):

| File | Link |
|---|---|
| Images (margin 0.25) | https://drive.google.com/uc?id=1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86 |
| Train labels | https://drive.google.com/uc?id=1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH |
| Val labels | https://drive.google.com/uc?id=1wOdja-ezstMEp81tX1a-EYkFebev4h7D |

You can also download them with `gdown` (installed by `requirements.txt`):

```powershell
mkdir C:\fairface_data
cd C:\fairface_data
gdown 1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86 -O fairface-img-margin025-trainval.zip
gdown 1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH -O fairface_label_train.csv
gdown 1wOdja-ezstMEp81tX1a-EYkFebev4h7D -O fairface_label_val.csv
```

Unzip the images **in place**, so the folder looks like this:

```
C:/fairface_data/
├── train/                     ← 00001.jpg, 00002.jpg, ...
├── val/                       ← 00001.jpg, ...
├── fairface_label_train.csv
└── fairface_label_val.csv
```

Keep the raw dataset on the local disk (not on `G:`): it is read thousands of
times during training, and reading from a streamed Drive folder is much slower.

### L4 — Check the paths in `config.py`

The local paths are already set in `config.py`:

```python
BASE_DIR = 'G:/My Drive/fairface_project'   # outputs (synced to Drive)
DATA_DIR = 'C:/fairface_data'               # raw FairFace images + label CSVs
```

Change them if your Drive letter or data folder is different. (The commented-out
lines above them are the Colab paths.)

### L5 — Run the pipeline

From the project folder, with the virtual environment active:

```powershell
python 01_make_splits.py
python 02_make_corruptions.py
python 03_train.py
python 04_evaluate.py
python 05_analyse.py
```

The details of each step (what it produces, options such as `--task`, `--race`
and `--aug`) are in Steps 1–5 below. Use `python` instead of `!python`.

**Note on Drive sync:** Step 2 writes about 300,000 small JPEGs
(200 sets × 1,500 images) to `corrupted_cache/`. Drive for Desktop syncs them
in the background, which can be slow and uses a lot of upload bandwidth, and
Step 4 reads them back. If this is a problem, either set Drive for Desktop to
"Mirror files" for this folder so a local copy is always kept, or point
`CORRUPTED_DIR` in `config.py` at a local folder (e.g. `C:/fairface_corrupted`)
and keep only checkpoints and results on Drive.

### Run times

The times quoted in Steps 1–5 are for a Colab TPU. On a local machine:

- **NVIDIA GPU:** broadly comparable; depends on the card and disk speed.
- **CPU only:** many times slower. For a quick end-to-end test, train a
  single configuration first, e.g.
  `python 03_train.py --task gender --race White --aug A0`,
  or temporarily lower `EPOCHS` in `config.py`.

---

## One-time Google Drive setup

All checkpoints, results, and corrupted images are saved to your Drive so they
survive between Colab sessions.

**Required Drive space:** approximately 8–12 GB total
(corrupted images ~6 GB, checkpoints ~1 GB, results ~1 GB)

---

## Step-by-step instructions (Colab)

### Step 0 — First-time Colab setup (run once per new runtime)

Open a new Colab notebook and set the runtime:
- Runtime → Change runtime type → **TPU v2-8** (or GPU if TPU unavailable)

Then run these cells in order:

**Cell A — Install dependencies**
```python
!pip install -q imagecorruptions pandas matplotlib seaborn scikit-learn tqdm gdown
```
Colab will prompt you to restart the runtime after this. Click Restart.

**Cell B — Mount Drive**
```python
from google.colab import drive
drive.mount('/content/drive')
```

**Cell C — Clone or upload the project files**
```python
# Option 1: zip the CURRENT project folder (not the old fairface_project.zip),
# upload it to Drive as fairface_project_code.zip, then unzip
import zipfile
with zipfile.ZipFile('/content/drive/MyDrive/fairface_project_code.zip') as z:
    z.extractall('/content/')

# Option 2: if you have a GitHub repo
# !git clone https://github.com/YOUR_USERNAME/fairface_project.git /content/fairface_project

%cd /content/fairface_project
```

**Cell D — Download FairFace (run once, ~10 minutes)**
```python
import os, zipfile, gdown

DATA_DIR = '/content/fairface_data'
os.makedirs(DATA_DIR, exist_ok=True)

# FairFace margin=0.25 images
gdown.download(
    'https://drive.google.com/uc?id=1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86',
    f'{DATA_DIR}/fairface-img-margin025-trainval.zip', quiet=False
)
# Train labels
gdown.download(
    'https://drive.google.com/uc?id=1i1L3Yqwaio7YSOCj7ftgk8ZZchPG7dmH',
    f'{DATA_DIR}/fairface_label_train.csv', quiet=False
)
# Val labels
gdown.download(
    'https://drive.google.com/uc?id=1wOdja-ezstMEp81tX1a-EYkFebev4h7D',
    f'{DATA_DIR}/fairface_label_val.csv', quiet=False
)

print('Extracting...')
with zipfile.ZipFile(f'{DATA_DIR}/fairface-img-margin025-trainval.zip') as z:
    z.extractall(DATA_DIR)
print('Done.')
```

**Cell E — Verify TPU**
```python
import torch
try:
    import torch_xla.core.xla_model as xm
    print('TPU:', xm.xla_device())
except ImportError:
    print('No TPU — using:', 'GPU' if torch.cuda.is_available() else 'CPU')
```

---

### Step 1 — Generate data splits (run once, ~2 minutes)

```python
!python 01_make_splits.py
```

Check the output for any ⚠ warnings about the 0–9 age bin count.
Results saved to: `Drive/fairface_project/splits/`

Middle Eastern has slightly fewer images than the 10,500 needed for the
standard split, so its test set is smaller than 1,500 and is stratified by
gender only (you will see a ⚠ message for it — this is expected).

---

### Step 2 — Generate corrupted test sets (run once, ~30–60 minutes)

```python
!python 02_make_corruptions.py
```

This generates 200 corrupted test sets (5 races × 8 corruptions × 5 severities).
It is safe to interrupt and re-run — completed sets are skipped automatically.
Results saved to: `Drive/fairface_project/corrupted_cache/`

---

### Step 3 — Train all models (~4–7 hours total on TPU)

```python
!python 03_train.py
```

The script skips any run whose checkpoint already exists, so it is safe to
re-run after a session timeout. Each individual run takes ~2–4 minutes on TPU.

**To run a subset (useful for testing or resuming):**
```python
# Gender task only
!python 03_train.py --task gender

# One specific race + aug level
!python 03_train.py --task gender --race White --aug A0

# Multiple aug levels
!python 03_train.py --aug A3 --aug A4
```

Checkpoints saved to: `Drive/fairface_project/checkpoints/`
Training logs saved to: `Drive/fairface_project/logs/`

---

### Step 4 — Evaluate all models (~1–2 hours)

```python
!python 04_evaluate.py
```

Skips runs that already have result files. Produces:
- One JSON per model run with full per-corruption accuracy
- `summary.csv` aggregating means and stds across seeds

**Sample size:** by default each test pass uses the first 300 images of the
test set, not all 1,500 (`EVAL_SAMPLE_SIZE = 300` at the top of
`04_evaluate.py`). Set it to `None` to use the full test sets; this makes
evaluation about 5× slower. Delete existing `*_results.json` files first,
or they will be skipped.

Results saved to: `Drive/fairface_project/results/`

---

### Step 5 — Generate plots and analysis

```python
!python 05_analyse.py
```

Generates all figures (~25 plots total):
- Clean accuracy vs aug level (per task)
- mCA vs aug level (per task)
- Robustness drop Δ heatmaps
- Accuracy vs severity curves (per race × aug level)
- Cross-race disparity gap charts

Figures saved to: `Drive/fairface_project/results/figures/`

---

## Resuming after a Colab timeout

After a session times out, re-run Cells A–C (install + mount + cd), then
continue from whichever script was interrupted. Steps 1 and 2 only need to
run once. Steps 3 and 4 automatically skip completed work.

---

## Expected sanity check

After Step 3, the first model you should check is:
`checkpoints/gender_white_A0_seed42.pt`

Open the matching log `logs/gender_white_A0_seed42.json` and check that
`best_val_acc` is ≥ 0.88. If it is lower, check:
- That IMAGE_DIR in config.py points to the correct folder
- That the split CSV has the right filepaths
- That normalisation is using ImageNet mean/std

---

## Key outputs for your paper

| File | Contents |
|---|---|
| `results/summary.csv` | Master results table (all runs, aggregated) |
| `results/figures/fig1_clean_acc_*.png` | Clean accuracy plots |
| `results/figures/fig2_mca_*.png` | Corruption robustness plots |
| `results/figures/fig3_delta_heatmap_*.png` | Robustness drop heatmaps |
| `results/figures/fig5_disparity_*.png` | Cross-race gap charts |
| `logs/*.json` | Full per-epoch training curves |
