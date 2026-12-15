"""
15_complementarity_significance.py

Puts confidence intervals and significance tests on the AlphaEarth
complementarity gains (Figure 5).

Reviewer 1, comment 8 and Reviewer 2, comment 1: the joint gains over
AlphaEarth are small (Delta R^2 up to 0.031); the manuscript should provide
confidence intervals / significance tests and say whether the gains are
meaningful. This script supplies per-(variable, modality) CIs on the joint
gain and a sign/bootstrap test that the gain exceeds zero.

Two modes
---------
--mode folds   (full, on the workstation)
    Reads per-fold cross-validated R^2 arrays for AE-alone, Mini-JEPA-alone,
    and the joint feature set, produced by re-running script 13 with the
    --dump_folds flag. Computes a PAIRED bootstrap CI on the per-fold gain
    (joint - max(ae, hj)) and a one-sided sign test that the gain > 0.
    This is the version to cite in the revision.

--mode summary (preview, runnable from the committed CSVs now)
    Reads <modality>__joint_predictive_gain.csv (mean +/- std per source).
    Builds a CONSERVATIVE normal-approximation CI on the gain by treating the
    joint and best-single R^2 as independent Gaussians (this ignores the
    positive fold-to-fold correlation between them, so it OVERSTATES the CI
    width: a real paired analysis will be tighter). Use only to eyeball
    magnitude and direction before the full run.

Outputs
-------
  <out>/complementarity_significance.csv
  <out>/fig_complementarity_significance.{pdf,png}   companion for Figure 5

Run (preview now):
  python 15_complementarity_significance.py --mode summary --csv_dir . --out ./out
Run (full, after re-running script 13 --dump_folds):
  python 15_complementarity_significance.py --mode folds --folds_dir reports/minijepas --out ./out
"""
from __future__ import annotations

import argparse
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it=None, **kw):
        return it if it is not None else iter(())

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
for _noisy in ('matplotlib', 'fontTools', 'PIL'):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (
    apply_rc, MODALITY_ORDER, MODALITY_LABEL, MODALITY_COLOR,
    ENVVAR_LABEL, ENVVAR_ORDER, AE_COLOR,
)

RNG = np.random.default_rng(20260603)


def first_existing(*cands):
    for c in cands:
        if c is not None and Path(c).exists():
            return Path(c)
    return None


def _infer_modality(path: Path) -> str | None:
    text = ('/'.join([path.stem] + [p.name for p in path.parents])).lower()
    for m in MODALITY_ORDER:
        if m in text:
            return m
    return None


def load_gain_long(csv_dir: Path) -> pd.DataFrame:
    """Find <modality> joint-predictive-gain CSVs wherever they live.

    Tries the flat review-bundle names and the per-modality report tree first,
    then falls back to a recursive search for any *joint_predictive_gain*.csv,
    inferring the modality from the file path (filename or a parent directory
    named after the modality). The single-model reports/complementarity file has
    no modality in its path and is therefore ignored, as intended.
    """
    seen: dict[str, Path] = {}
    for m in MODALITY_ORDER:
        f = first_existing(
            csv_dir / f'{m}__joint_predictive_gain.csv',
            csv_dir / 'reports' / 'minijepas' / m / 'complementarity' / 'joint_predictive_gain.csv',
            csv_dir / 'reports' / 'minijepas' / m / 'complementarity' / 'hydrojepa_joint_predictive_gain.csv',
            csv_dir / 'reports' / 'complementarity' / m / 'joint_predictive_gain.csv',
        )
        if f is not None:
            seen[m] = f
    if len(seen) < len(MODALITY_ORDER):
        for f in sorted(csv_dir.rglob('*joint_predictive_gain*.csv')):
            m = _infer_modality(f)
            if m and m not in seen:
                seen[m] = f
    if seen:
        logging.info('Found complementarity CSVs:\n  ' +
                     '\n  '.join(f'{m}: {f}' for m, f in seen.items()))
    rows = []
    for m, f in seen.items():
        d = pd.read_csv(f)
        d['modality'] = m
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def discover_folds_files(fdir: Path) -> dict:
    """Find <modality> joint_gain_folds.csv anywhere under fdir, inferring the
    modality from the path (mirrors load_gain_long)."""
    seen: dict[str, Path] = {}
    for m in MODALITY_ORDER:
        f = first_existing(
            fdir / f'{m}__joint_gain_folds.csv',
            fdir / 'reports' / 'minijepas' / m / 'complementarity' / 'joint_gain_folds.csv',
        )
        if f is not None:
            seen[m] = f
    if len(seen) < len(MODALITY_ORDER):
        for f in sorted(fdir.rglob('*joint_gain_folds*.csv')):
            m = _infer_modality(f)
            if m and m not in seen:
                seen[m] = f
    return seen


def best_per_variable(long_df: pd.DataFrame) -> pd.DataFrame:
    idx = long_df.groupby('variable')['r2_joint_mean'].idxmax()
    return long_df.loc[idx].reset_index(drop=True)


def gain_ci_summary(row, B: int = 20000) -> tuple[float, float, float, float]:
    """Conservative normal-approx CI on gain = joint - max(ae, hj).

    Treats joint, ae, hj as independent normals with the reported per-source
    std. Returns (gain_mean, ci_lo, ci_hi, p_gain_gt_0).
    """
    joint = RNG.normal(row['r2_joint_mean'], max(row['r2_joint_std'], 1e-9), B)
    ae = RNG.normal(row['r2_ae_mean'], max(row['r2_ae_std'], 1e-9), B)
    hj = RNG.normal(row['r2_hj_mean'], max(row['r2_hj_std'], 1e-9), B)
    gain = joint - np.maximum(ae, hj)
    lo, hi = np.percentile(gain, [2.5, 97.5])
    p_gt0 = float(np.mean(gain <= 0))  # one-sided: prob the gain is not positive
    return float(gain.mean()), float(lo), float(hi), p_gt0


def paired_bootstrap_gain(joint_folds, ae_folds, hj_folds, B: int = 20000):
    """Full mode: paired bootstrap over folds. Gain = joint - max(ae, hj)
    computed per fold, then bootstrapped."""
    joint = np.asarray(joint_folds, float)
    ae = np.asarray(ae_folds, float)
    hj = np.asarray(hj_folds, float)
    gain = joint - np.maximum(ae, hj)
    n = len(gain)
    idx = RNG.integers(0, n, size=(B, n))
    boot = gain[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_gt0 = float(np.mean(boot <= 0))
    return float(gain.mean()), float(lo), float(hi), p_gt0


def run_summary(csv_dir: Path, out: Path):
    long_df = load_gain_long(csv_dir)
    if long_df.empty:
        sys.exit('No joint_predictive_gain CSVs found. Point --csv_dir at the '
                 'folder containing your reports/ tree (searched recursively), '
                 'e.g. --csv_dir .')
    winners = best_per_variable(long_df).set_index('variable').reindex(ENVVAR_ORDER).reset_index()

    rows = []
    logging.info(f'Computing gain CIs for {len(winners)} variables (normal-approx preview)')
    for _, r in tqdm(list(winners.iterrows()), desc='gain CIs', unit='var'):
        g, lo, hi, p = gain_ci_summary(r)
        rows.append({
            'variable': r['variable'], 'label': ENVVAR_LABEL[r['variable']],
            'modality': r['modality'], 'modality_label': MODALITY_LABEL[r['modality']],
            'r2_ae': r['r2_ae_mean'], 'r2_hj': r['r2_hj_mean'], 'r2_joint': r['r2_joint_mean'],
            'gain': g, 'ci_lo': lo, 'ci_hi': hi, 'p_gain_not_positive': p,
            'ci_excludes_zero': bool(lo > 0 or hi < 0),
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['summary', 'folds'], default='summary')
    p.add_argument('--csv_dir', default='.')
    p.add_argument('--folds_dir', default=None,
                   help='Dir with <modality>__joint_gain_folds.csv (mode=folds)')
    p.add_argument('--out', default='./out')
    args = p.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    apply_rc()

    if args.mode == 'summary':
        res = run_summary(Path(args.csv_dir), out)
        note = ('Conservative normal-approx CI (independent-Gaussian preview). '
                'Paired fold bootstrap will be tighter.')
    else:
        # folds mode: expects per-(modality,variable) fold arrays
        fdir = Path(args.folds_dir or args.csv_dir)
        rows = []
        long_summary = load_gain_long(Path(args.csv_dir))
        winners = best_per_variable(long_summary)
        logging.info(f'Paired fold bootstrap for {len(winners)} variables')
        folds_index = discover_folds_files(fdir)
        if not folds_index:
            sys.exit('No joint_gain_folds.csv found. Re-run script 13 (the '
                     'patched version dumps per-fold R²), then point --folds_dir '
                     'at the reports/ tree (searched recursively).')
        logging.info('Found per-fold CSVs:\n  ' +
                     '\n  '.join(f'{m}: {f}' for m, f in folds_index.items()))
        for _, w in tqdm(list(winners.iterrows()), desc='paired fold bootstrap', unit='var'):
            m, v = w['modality'], w['variable']
            f = folds_index.get(m)
            if f is None:
                logging.warning(f'No per-fold file for {m}; skipping {v}')
                continue
            df = pd.read_csv(f)
            df = df[df['variable'] == v]
            if df.empty:
                continue
            g, lo, hi, pp = paired_bootstrap_gain(df['r2_joint'], df['r2_ae'], df['r2_hj'])
            rows.append({'variable': v, 'label': ENVVAR_LABEL[v], 'modality': m,
                         'modality_label': MODALITY_LABEL[m], 'gain': g,
                         'ci_lo': lo, 'ci_hi': hi, 'p_gain_not_positive': pp,
                         'ci_excludes_zero': bool(lo > 0 or hi < 0)})
        res = pd.DataFrame(rows)
        note = 'Paired fold bootstrap (full).'

    res.to_csv(out / 'complementarity_significance.csv', index=False)

    # Forest plot of gains with CIs
    res = res.set_index('variable').reindex([v for v in ENVVAR_ORDER if v in res['variable'].values]).reset_index()
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    y = np.arange(len(res))[::-1]
    for yi, (_, r) in zip(y, res.iterrows()):
        col = MODALITY_COLOR.get(r['modality'], '#888888')
        ax.errorbar(r['gain'], yi,
                    xerr=[[r['gain'] - r['ci_lo']], [r['ci_hi'] - r['gain']]],
                    fmt='o', ms=7, color=col, ecolor=col, elinewidth=1.6,
                    capsize=4, capthick=1.3, zorder=3)
        marker = '\u2605' if r['ci_excludes_zero'] else ''
        ax.text(r['ci_hi'] + 0.004, yi,
                f"{r['gain']:+.3f}  +{MODALITY_LABEL[r['modality']]} {marker}",
                va='center', ha='left', fontsize=8.3, color=col, fontweight='bold')
    ax.axvline(0, color='#333333', lw=0.8, ls='-', zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([ENVVAR_LABEL[v] for v in res['variable']])
    ax.set_xlabel('Joint gain over best single source,  Delta R^2  (95% CI)')
    ax.set_title('Complementarity gains with confidence intervals\n'
                 '(star = CI excludes zero)', fontsize=11)
    ax.grid(True, axis='x', lw=0.5, color='#E2E2E2'); ax.set_axisbelow(True)
    ax.set_xlim(-0.03, 0.06)
    ax.text(0.99, -0.16, note, transform=ax.transAxes, ha='right', va='top',
            fontsize=7, color='#888888', style='italic')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'fig_complementarity_significance.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(res.to_string(index=False))
    print('\n' + note)


if __name__ == '__main__':
    main()
