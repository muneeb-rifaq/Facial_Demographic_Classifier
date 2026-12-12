"""
05_analyse.py
=============
Run after 04_evaluate.py.

Generates, in RESULTS_DIR:

figures/  (PNG)
  1. fig1_clean_acc_{task}.png        Clean accuracy vs augmentation level (per race)
  2. fig2_mca_{task}.png              mCA vs augmentation level (per race)
  3. fig3_delta_heatmap_{task}.png    Robustness drop (race x aug level)
  4. fig4_severity_*.png              Accuracy vs severity, one line per corruption
  5. fig5_disparity_{task}.png        Cross-race disparity gap (max - min mCA)

compiled_csv/  (CSV, a compiled copy of every *_results.json)
  all_results_long.csv     one row per model x corruption x severity
  models_overview.csv      one row per model: clean metrics, mCA, delta
  models_wide.csv          one row per model, one column per corruption_severity
  seed_averaged_long.csv   seed mean / std per group x corruption x severity

recommendations/  (CSV, which augmentation level to use; "ALL races" = one shared model)
  best_overall.csv         best level per task x race on clean acc, mCA and delta
  best_by_corruption.csv   best level per task x race x corruption (mean over 5 severities)
  best_by_severity.csv     best level per task x race x corruption x severity
  win_counts.csv           how often each level is the best, per task x race
"""

import os, json, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from config import (
    RACES, AUG_LEVELS, TASKS, CORRUPTIONS, SEVERITIES,
    RESULTS_DIR
)

FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
CSV_DIR     = os.path.join(RESULTS_DIR, 'compiled_csv')
REC_DIR     = os.path.join(RESULTS_DIR, 'recommendations')
os.makedirs(FIGURES_DIR, exist_ok=True)

# Accuracy gaps smaller than this (0.02 = 2 points) are treated as ties, because
# the 300-image evaluation samples carry roughly +/-2-3 points of sampling noise.
NOISE_MARGIN = 0.02

# Augmentation levels that get a severity-curve figure (fig 4) for every race.
# A0 is included so the effect of augmentation can be compared with no augmentation.
SEVERITY_PLOT_LEVELS = ['A0', 'A3', 'A4']

# ── Colour palette — one per race ─────────────────────────────────────────────
RACE_COLORS = {
    'White':          '#4E79A7',
    'Black':          '#F28E2B',
    'East Asian':     '#59A14F',
    'Indian':         '#E15759',
    'Middle Eastern': '#B07AA1',
}

AUG_DISPLAY = ['A0\n(none)', 'A1\n(mild)', 'A2\n(mod)', 'A3\n(M=9)', 'A4\n(M=12)']


# ── Small helpers ─────────────────────────────────────────────────────────────

def _to_number(v):
    """Accept a plain number, or a dict that holds the accuracy. Else NaN."""
    if isinstance(v, bool):
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        for k in ('acc', 'accuracy', 'top1', 'value'):
            if k in v and isinstance(v[k], (int, float)):
                return float(v[k])
    return np.nan


def _race_series(sub, race, mean_col, std_col):
    """Means and error-bar sizes across AUG_LEVELS for one race.
    Single-seed levels have a NaN std; it is shown as no error bar."""
    rdf = sub[sub['race'] == race].set_index('aug_level')
    ys  = [rdf.loc[a, mean_col] if a in rdf.index else np.nan for a in AUG_LEVELS]
    es  = [rdf.loc[a, std_col]  if a in rdf.index else 0      for a in AUG_LEVELS]
    es  = np.nan_to_num(np.array(es, dtype=float), nan=0.0)
    return ys, es


# ── Load data ─────────────────────────────────────────────────────────────────

def load_summary():
    path = os.path.join(RESULTS_DIR, 'summary.csv')
    if not os.path.exists(path):
        raise FileNotFoundError('summary.csv not found. Run 04_evaluate.py first.')
    return pd.read_csv(path)


def load_all_run_results():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, '*_results.json')))
    results = []
    for f in files:
        try:
            with open(f) as fp:
                results.append(json.load(fp))
        except (json.JSONDecodeError, OSError) as e:
            print(f'  WARNING: skipped unreadable file {os.path.basename(f)}: {e}')
    return results


# ── Compiled CSV export ───────────────────────────────────────────────────────

def _flatten_meta(r):
    """Top-level fields of one result file except 'corrupted'.
    One level of nesting is flattened (e.g. clean: {acc: ..} -> clean_acc)."""
    out = {}
    for k, v in r.items():
        if k == 'corrupted':
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                if isinstance(v2, (str, int, float, bool)) or v2 is None:
                    out[f'{k}_{k2}'] = v2
    return out


def export_compiled_csvs(all_results):
    os.makedirs(CSV_DIR, exist_ok=True)

    long_rows, overview_rows, wide_rows = [], [], []

    for r in all_results:
        meta = _flatten_meta(r)
        key  = {'task': r.get('task'), 'race': r.get('race'),
                'aug_level': r.get('aug_level'), 'seed': r.get('seed')}

        accs, wide = [], {}
        for corruption, sevs in (r.get('corrupted') or {}).items():
            for sev, v in sevs.items():
                acc = _to_number(v)
                try:
                    sev_i = int(sev)
                except (TypeError, ValueError):
                    sev_i = sev
                long_rows.append({**key, 'corruption': corruption,
                                  'severity': sev_i, 'accuracy': acc})
                wide[f'{corruption}_s{sev_i}'] = acc
                accs.append(acc)

        valid = [a for a in accs if not np.isnan(a)]
        mca   = float(np.mean(valid)) if valid else np.nan

        row = {**key}
        row.update({k: v for k, v in meta.items() if k not in key})
        row['n_corrupted_sets'] = len(valid)
        row['mca'] = mca
        clean = next((row[c] for c in ('clean_acc', 'clean_accuracy',
                                       'clean_acc_mean', 'clean')
                      if isinstance(row.get(c), (int, float))), np.nan)
        row['delta'] = clean - mca if not np.isnan(clean) else np.nan
        overview_rows.append(row)
        wide_rows.append({**key, **wide})

    if not long_rows:
        print('  No corrupted-accuracy entries found in the JSON files.')
        if all_results:
            print(f'  Keys of one file: {list(all_results[0].keys())}')
        return None, None

    sort_cols = ['task', 'race', 'aug_level', 'seed']
    df_long = pd.DataFrame(long_rows).sort_values(
        sort_cols + ['corruption', 'severity'])
    df_over = pd.DataFrame(overview_rows).sort_values(sort_cols)
    df_wide = pd.DataFrame(wide_rows).sort_values(sort_cols)

    df_avg = (df_long
              .groupby(['task', 'race', 'aug_level', 'corruption', 'severity'])
              ['accuracy']
              .agg(acc_mean='mean', acc_std='std', n_seeds='count')
              .reset_index())

    files = {
        'all_results_long.csv':   df_long,
        'models_overview.csv':    df_over,
        'models_wide.csv':        df_wide,
        'seed_averaged_long.csv': df_avg,
    }
    for name, d in files.items():
        path = os.path.join(CSV_DIR, name)
        d.to_csv(path, index=False)
        print(f'  Saved: {path}  ({len(d)} rows)')

    print(f'  models_overview.csv columns: {list(df_over.columns)}')
    if df_over['delta'].isna().all():
        print('  Note: no clean-accuracy field recognised, so delta is empty.')

    return df_avg, df_over


# ── Recommendations: which augmentation level to use ─────────────────────────

def _sort_rec(df):
    """Order rows by task, race (config order, 'ALL races' last), corruption, severity."""
    d = df.copy()
    d['race'] = pd.Categorical(d['race'], RACES + ['ALL races'], ordered=True)
    if 'corruption' in d.columns:
        cats = list(dict.fromkeys(CORRUPTIONS + list(d['corruption'].unique())))
        d['corruption'] = pd.Categorical(d['corruption'], cats, ordered=True)
    cols = [c for c in ('task', 'race', 'corruption', 'severity') if c in d.columns]
    d = d.sort_values(cols).reset_index(drop=True)
    for c in ('race', 'corruption'):
        if c in d.columns:
            d[c] = d[c].astype(str)
    return d


def _best_table(df_avg, group_cols):
    """Best augmentation level for each combination of group_cols.
    Accuracy is averaged over every dimension not in group_cols."""
    lvl = (df_avg.groupby(group_cols + ['aug_level'], as_index=False)
                 .agg(acc=('acc_mean', 'mean'), n_seeds=('n_seeds', 'min')))
    rows = []
    for keys, g in lvl.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        g      = g.sort_values('acc', ascending=False)
        best   = g.iloc[0]
        second = g.iloc[1] if len(g) > 1 else None
        a0     = g[g['aug_level'] == 'A0']
        a0_acc = float(a0['acc'].iloc[0]) if len(a0) else np.nan
        margin = float(best['acc'] - second['acc']) if second is not None else np.nan

        row = dict(zip(group_cols, keys))
        row.update(
            best_level=best['aug_level'],
            best_acc=float(best['acc']),
            second_level=second['aug_level'] if second is not None else '',
            second_acc=float(second['acc']) if second is not None else np.nan,
            margin_over_second=margin,
            a0_acc=a0_acc,
            gain_over_a0=float(best['acc']) - a0_acc,
            verdict='clear' if margin >= NOISE_MARGIN else 'tie (within noise)',
            levels_within_noise_of_best=' '.join(
                sorted(g[g['acc'] >= best['acc'] - NOISE_MARGIN]['aug_level'])),
            best_level_n_seeds=int(best['n_seeds']),
        )
        rows.append(row)
    return _sort_rec(pd.DataFrame(rows)).round(4)


def _best_overall(df_over):
    """Best level per task x race on clean accuracy, mCA and delta (lower is better)."""
    d = pd.concat([df_over, df_over.assign(race='ALL races')], ignore_index=True)
    metrics = [m for m in ('clean_acc', 'mca', 'delta') if m in d.columns]
    lvl = (d.groupby(['task', 'race', 'aug_level'], as_index=False)
             .agg(**{m: (m, 'mean') for m in metrics},
                  n_models=('aug_level', 'size')))
    rows = []
    for (task, race), g in lvl.groupby(['task', 'race']):
        row = {'task': task, 'race': race}
        for m, lower_is_better in (('clean_acc', False), ('mca', False), ('delta', True)):
            if m not in g.columns or g[m].isna().all():
                continue
            gs = g.sort_values(m, ascending=lower_is_better)
            row[f'best_{m}_level']  = gs.iloc[0]['aug_level']
            row[f'best_{m}']        = float(gs.iloc[0][m])
            row[f'{m}_margin_over_second'] = float(abs(gs.iloc[0][m] - gs.iloc[1][m]))
        a0 = g[g['aug_level'] == 'A0']
        if 'mca' in g.columns and len(a0) and 'best_mca' in row:
            row['mca_gain_over_a0'] = row['best_mca'] - float(a0['mca'].iloc[0])
        rows.append(row)
    return _sort_rec(pd.DataFrame(rows)).round(4)


def export_recommendations(df_avg, df_over):
    os.makedirs(REC_DIR, exist_ok=True)

    # "ALL races" = mean over the five races, i.e. the best single level to ship
    # if one model setting has to serve every group.
    df_all = pd.concat([df_avg, df_avg.assign(race='ALL races')], ignore_index=True)

    t_overall = _best_overall(df_over)
    t_corr    = _best_table(df_all, ['task', 'race', 'corruption'])
    t_sev     = _best_table(df_all, ['task', 'race', 'corruption', 'severity'])

    # How often each level is the best, over all corruption x severity cells
    won = t_sev.groupby(['task', 'race', 'best_level']).size().rename('cells_won')
    won.index = won.index.set_names(['task', 'race', 'aug_level'])
    clr = (t_sev[t_sev['verdict'] == 'clear']
           .groupby(['task', 'race', 'best_level']).size().rename('clear_wins'))
    clr.index = clr.index.set_names(['task', 'race', 'aug_level'])
    idx = pd.MultiIndex.from_product(
        [sorted(t_sev['task'].unique()), RACES + ['ALL races'], AUG_LEVELS],
        names=['task', 'race', 'aug_level'])
    t_wins = (pd.DataFrame(index=idx).join(won).join(clr).fillna(0)
                .astype({'cells_won': int, 'clear_wins': int}).reset_index())
    total = t_sev.groupby(['task', 'race']).size().rename('cells_total').reset_index()
    t_wins = t_wins.merge(total, on=['task', 'race'])
    t_wins['share_of_cells'] = (t_wins['cells_won'] / t_wins['cells_total']).round(3)
    t_wins = _sort_rec(t_wins)

    files = {
        'best_overall.csv':       t_overall,
        'best_by_corruption.csv': t_corr,
        'best_by_severity.csv':   t_sev,
        'win_counts.csv':         t_wins,
    }
    for name, d in files.items():
        path = os.path.join(REC_DIR, name)
        d.to_csv(path, index=False)
        print(f'  Saved: {path}  ({len(d)} rows)')

    show = [c for c in ('task', 'race', 'best_clean_acc_level', 'best_mca_level',
                        'best_delta_level', 'mca_gain_over_a0') if c in t_overall.columns]
    print('\n  Best level overall (per task and race):')
    print(t_overall[show].to_string(index=False))


# ── Figure 1: Clean accuracy vs aug level ────────────────────────────────────

def plot_clean_acc(df, task):
    fig, ax = plt.subplots(figsize=(8, 5))
    sub = df[df['task'] == task]

    for race in RACES:
        ys, es = _race_series(sub, race, 'clean_acc_mean', 'clean_acc_std')
        ax.errorbar(range(len(AUG_LEVELS)), ys, yerr=es,
                    label=race, color=RACE_COLORS[race],
                    marker='o', linewidth=2, capsize=4)

    ax.set_xticks(range(len(AUG_LEVELS)))
    ax.set_xticklabels(AUG_DISPLAY, fontsize=9)
    ax.set_ylabel('Clean Accuracy')
    ax.set_title(f'Clean Accuracy vs Augmentation Level — {task.capitalize()} Task')
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f'fig1_clean_acc_{task}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out}')


# ── Figure 2: mCA vs aug level ────────────────────────────────────────────────

def plot_mca(df, task):
    fig, ax = plt.subplots(figsize=(8, 5))
    sub = df[df['task'] == task]

    for race in RACES:
        ys, es = _race_series(sub, race, 'mca_mean', 'mca_std')
        ax.errorbar(range(len(AUG_LEVELS)), ys, yerr=es,
                    label=race, color=RACE_COLORS[race],
                    marker='s', linewidth=2, capsize=4)

    ax.set_xticks(range(len(AUG_LEVELS)))
    ax.set_xticklabels(AUG_DISPLAY, fontsize=9)
    ax.set_ylabel('Mean Corruption Accuracy (mCA)')
    ax.set_title(f'mCA vs Augmentation Level — {task.capitalize()} Task')
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f'fig2_mca_{task}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out}')


# ── Figure 3: Δ heatmap ───────────────────────────────────────────────────────

def plot_delta_heatmap(df, task):
    sub   = df[df['task'] == task]
    pivot = sub.pivot(index='race', columns='aug_level', values='delta_mean')
    pivot = pivot.reindex(index=RACES, columns=AUG_LEVELS)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlOrRd',
                ax=ax, linewidths=0.5,
                cbar_kws={'label': 'Robustness Drop Δ (Clean − mCA)'})
    ax.set_title(f'Robustness Drop Δ — {task.capitalize()} Task\n'
                 f'(Higher = more degraded by corruption)')
    ax.set_xlabel('Augmentation Level')
    ax.set_ylabel('')
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f'fig3_delta_heatmap_{task}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out}')


# ── Figure 4: Accuracy vs severity curves ────────────────────────────────────

def plot_severity_curves(all_results, task, race, aug='A3'):
    """One plot per (task, race, aug): accuracy vs severity for each corruption,
    averaged across seeds."""
    runs = [r for r in all_results
            if r.get('task') == task and r.get('race') == race
            and r.get('aug_level') == aug]
    if not runs:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = plt.cm.tab10.colors

    for i, corruption in enumerate(CORRUPTIONS):
        mean_per_sev = []
        for sev in SEVERITIES:
            vals = []
            for r in runs:
                sev_dict = (r.get('corrupted') or {}).get(corruption, {})
                # JSON keys are strings after json.load, so try both forms
                v = _to_number(sev_dict.get(str(sev), sev_dict.get(sev)))
                if not np.isnan(v):
                    vals.append(v)
            mean_per_sev.append(np.mean(vals) if vals else np.nan)
        label = corruption.replace('_', ' ').title()
        ax.plot(SEVERITIES, mean_per_sev,
                marker='o', label=label, color=colors[i % 10])

    ax.set_xlabel('Severity Level')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'Accuracy vs Severity — {task.capitalize()} | {race} | {aug}')
    ax.set_xticks(SEVERITIES)
    ax.legend(fontsize=7, ncol=2)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.grid(alpha=0.3)
    fig.tight_layout()

    race_slug = race.lower().replace(' ', '_')
    out = os.path.join(FIGURES_DIR,
                       f'fig4_severity_{task}_{race_slug}_{aug}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out}')


# ── Figure 5: Cross-race disparity gap ───────────────────────────────────────

def plot_disparity_gap(df, task, metric='mca_mean'):
    sub = df[df['task'] == task]
    gaps = []
    for aug in AUG_LEVELS:
        adf  = sub[sub['aug_level'] == aug]
        vals = adf[metric].dropna()
        gaps.append(vals.max() - vals.min() if len(vals) > 1 else 0)

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(len(AUG_LEVELS)), gaps,
                  color='steelblue', alpha=0.8)
    ax.set_xticks(range(len(AUG_LEVELS)))
    ax.set_xticklabels(AUG_DISPLAY, fontsize=9)
    ax.set_ylabel('Max − Min mCA across races')
    ax.set_title(f'Cross-Race Disparity Gap — {task.capitalize()} Task')
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    for bar, val in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f'fig5_disparity_{task}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print('Loading results...')
    all_results = load_all_run_results()
    print(f'  Loaded {len(all_results)} model result files.')

    # CSV export first: it needs only the JSON files, so it still runs
    # even if summary.csv is missing. A failure here never blocks the figures.
    print('\n── Exporting compiled CSVs...')
    df_avg = df_over = None
    try:
        df_avg, df_over = export_compiled_csvs(all_results)
    except Exception as e:
        print(f'  CSV export failed (figures are unaffected): {e}')

    print('\n── Building recommendations...')
    try:
        if df_avg is not None:
            export_recommendations(df_avg, df_over)
        else:
            print('  Skipped: no compiled data available.')
    except Exception as e:
        print(f'  Recommendations failed (figures are unaffected): {e}')

    df = load_summary()

    for task in TASKS:
        print(f'\n── Generating plots for task: {task}')
        plot_clean_acc(df, task)
        plot_mca(df, task)
        plot_delta_heatmap(df, task)
        plot_disparity_gap(df, task)

        # Severity curves for each race at the chosen augmentation levels
        for race in RACES:
            for aug in SEVERITY_PLOT_LEVELS:
                plot_severity_curves(all_results, task, race, aug)

    print(f'\n✓ All figures saved to {FIGURES_DIR}')
    print(f'✓ Compiled CSVs in {CSV_DIR}')
    print(f'✓ Recommendations in {REC_DIR}')


if __name__ == '__main__':
    main()