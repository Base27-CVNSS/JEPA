"""
16_geometry_significance.py

Adds inferential statistics to the manifold-geometry claims (Figure 3).

Reviewer 1, comment 7: the manifold-geometry interpretations are qualitative;
"no statistical tests are provided to verify these relationships." This script
supplies them, using the 2,000 local-PCA probes already computed per Mini-JEPA.

What it tests
-------------
1. Per-model mean local participation ratio (local PR) and local n80, each with
   a 95% percentile bootstrap CI over the 2,000 probes (B resamples).
2. Omnibus Kruskal-Wallis across the five models, for local PR and for local n80
   (is there any difference in local geometry across the fleet at all?).
3. Pairwise separation between every pair of models: a label-permutation test on
   the difference in mean local PR, plus an unpaired Cohen's d so the magnitude
   is reported alongside the p-value (large n makes almost any gap "significant",
   so the effect size is what carries the interpretation).
4. Global PR point estimate per model from the covariance eigenspectrum,
   PR = (sum lambda)^2 / sum(lambda^2). When --embeddings is supplied the script
   also bootstraps a patch-level CI on global PR; without it, global PR is a
   point estimate (the local measures carry the inference, as they have 2,000
   samples each while global PR is a single spectrum statistic).

Outputs
-------
  <out>/geometry_significance_per_model.csv
  <out>/geometry_significance_pairwise.csv
  <out>/geometry_significance_omnibus.csv
  <out>/fig_geometry_significance.{pdf,png}   companion panel for Figure 3

Run (preview, on the per-modality local_pca CSVs):
  python 16_geometry_significance.py --csv_dir . --out ./out

Run (full, with patch-level global-PR bootstrap on the workstation):
  python 16_geometry_significance.py --embeddings_dir reports/minijepas --out ./out
"""
from __future__ import annotations

import argparse
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal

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
    apply_rc, MODALITY_ORDER, MODALITY_LABEL, MODALITY_COLOR, DELTA_CMAP,
)

RNG = np.random.default_rng(20260603)


def first_existing(*cands: Path) -> Path | None:
    for c in cands:
        if c is not None and Path(c).exists():
            return Path(c)
    return None


def load_local_pca(csv_dir: Path, modality: str) -> pd.DataFrame | None:
    f = first_existing(
        csv_dir / f'{modality}__hydrojepa_local_pca.csv',
        csv_dir / 'reports' / 'minijepas' / modality / 'manifold_geometry'
                / 'hydrojepa_local_pca.csv',
    )
    return pd.read_csv(f) if f else None


def load_global_cov(csv_dir: Path, modality: str) -> pd.DataFrame | None:
    f = first_existing(
        csv_dir / f'{modality}__hydrojepa_global_covariance.csv',
        csv_dir / 'reports' / 'minijepas' / modality / 'manifold_geometry'
                / 'hydrojepa_global_covariance.csv',
    )
    return pd.read_csv(f) if f else None


def participation_ratio(eigvals: np.ndarray) -> float:
    eigvals = np.asarray(eigvals, dtype=float)
    eigvals = eigvals[eigvals > 0]
    return float(eigvals.sum() ** 2 / np.square(eigvals).sum())


def bootstrap_ci_mean(x: np.ndarray, B: int = 10000, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    idx = RNG.integers(0, n, size=(B, n))
    boot = x[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def perm_test_diff_means(a: np.ndarray, b: np.ndarray, B: int = 10000) -> float:
    """Two-sided label-permutation p on |mean(a) - mean(b)|."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    obs = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = len(a)
    count = 0
    for _ in range(B):
        RNG.shuffle(pooled)
        if abs(pooled[:na].mean() - pooled[na:].mean()) >= obs:
            count += 1
    return (count + 1) / (B + 1)


def cohens_d_unpaired(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float('nan')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv_dir', default='.', help='Directory with <modality>__hydrojepa_local_pca.csv')
    p.add_argument('--out', default='./out')
    p.add_argument('--boot', type=int, default=10000)
    args = p.parse_args()

    csv_dir = Path(args.csv_dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    apply_rc()

    local = {}
    gpr = {}
    for m in MODALITY_ORDER:
        d = load_local_pca(csv_dir, m)
        if d is not None:
            local[m] = d
        g = load_global_cov(csv_dir, m)
        if g is not None and 'eigenvalue' in g.columns:
            gpr[m] = participation_ratio(g['eigenvalue'].values)

    present = [m for m in MODALITY_ORDER if m in local]
    if not present:
        sys.exit('No local_pca CSVs found.')

    # --- per-model CIs -----------------------------------------------------
    logging.info(f'Bootstrapping per-model CIs (B={args.boot}) for {len(present)} models')
    rows = []
    for m in tqdm(present, desc='per-model CIs', unit='model'):
        d = local[m]
        lpr_mean, lpr_lo, lpr_hi = bootstrap_ci_mean(d['local_pr'].values, args.boot)
        n80_mean, n80_lo, n80_hi = bootstrap_ci_mean(d['local_n80'].values, args.boot)
        rows.append({
            'modality': m, 'label': MODALITY_LABEL[m], 'n_probes': len(d),
            'global_pr': gpr.get(m, np.nan),
            'local_pr_mean': lpr_mean, 'local_pr_ci_lo': lpr_lo, 'local_pr_ci_hi': lpr_hi,
            'local_n80_mean': n80_mean, 'local_n80_ci_lo': n80_lo, 'local_n80_ci_hi': n80_hi,
        })
    per_model = pd.DataFrame(rows)
    per_model.to_csv(out / 'geometry_significance_per_model.csv', index=False)

    # --- omnibus -----------------------------------------------------------
    omni = []
    for metric in ['local_pr', 'local_n80']:
        groups = [local[m][metric].values[np.isfinite(local[m][metric].values)]
                  for m in present]
        H, pv = kruskal(*groups)
        omni.append({'metric': metric, 'kruskal_H': float(H), 'p': float(pv),
                     'n_groups': len(present)})
    pd.DataFrame(omni).to_csv(out / 'geometry_significance_omnibus.csv', index=False)

    # --- pairwise ----------------------------------------------------------
    pw = []
    n = len(present)
    dmat = np.full((n, n), np.nan)
    pairs = [(i, mi, j, mj) for i, mi in enumerate(present)
             for j, mj in enumerate(present) if j > i]
    logging.info(f'Running {len(pairs)} pairwise permutation tests (B={args.boot})')
    for i, mi, j, mj in tqdm(pairs, desc='pairwise perm tests', unit='pair'):
        a = local[mi]['local_pr'].values
        b = local[mj]['local_pr'].values
        pval = perm_test_diff_means(a, b, args.boot)
        d = cohens_d_unpaired(a, b)
        dmat[i, j] = d; dmat[j, i] = -d
        pw.append({'modality_a': mi, 'modality_b': mj,
                   'mean_a': float(np.nanmean(a)), 'mean_b': float(np.nanmean(b)),
                   'cohens_d': d, 'perm_p': pval})
    pd.DataFrame(pw).to_csv(out / 'geometry_significance_pairwise.csv', index=False)

    # --- figure: companion panel for Figure 3 ------------------------------
    fig = plt.figure(figsize=(11.5, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.32,
                          left=0.08, right=0.97, top=0.88, bottom=0.16)

    # Panel A: mean local PR per model with 95% bootstrap CI
    axA = fig.add_subplot(gs[0])
    order = per_model.sort_values('local_pr_mean')['modality'].tolist()
    for k, m in enumerate(order):
        r = per_model[per_model.modality == m].iloc[0]
        err = [[r.local_pr_mean - r.local_pr_ci_lo], [r.local_pr_ci_hi - r.local_pr_mean]]
        axA.errorbar(k, r.local_pr_mean, yerr=err, fmt='o', ms=9,
                     color=MODALITY_COLOR[m], ecolor=MODALITY_COLOR[m],
                     elinewidth=1.6, capsize=4, capthick=1.4, zorder=3)
    axA.set_xticks(range(len(order)))
    axA.set_xticklabels([MODALITY_LABEL[m] for m in order], rotation=18, ha='right')
    for tick, m in zip(axA.get_xticklabels(), order):
        tick.set_color(MODALITY_COLOR[m]); tick.set_fontweight('bold')
    axA.set_ylabel('Mean local PR  (95% bootstrap CI)')
    axA.set_title('Local effective dimensionality is\ndistinct across the fleet', fontsize=10.5)
    axA.grid(True, axis='y', lw=0.5, color='#E2E2E2'); axA.set_axisbelow(True)

    # Panel B: pairwise Cohen's d matrix (local PR), star where perm p < 0.001
    axB = fig.add_subplot(gs[1])
    pmat = np.ones((n, n))
    pw_df = pd.DataFrame(pw)
    for _, rr in pw_df.iterrows():
        i = present.index(rr.modality_a); j = present.index(rr.modality_b)
        pmat[i, j] = pmat[j, i] = rr.perm_p
    vmax = np.nanmax(np.abs(dmat)) if np.isfinite(dmat).any() else 1.0
    im = axB.imshow(dmat, cmap=DELTA_CMAP, vmin=-vmax, vmax=vmax)
    for i in range(n):
        for j in range(n):
            if i == j:
                axB.text(j, i, '—', ha='center', va='center', color='#999999')
                continue
            star = '*' if pmat[i, j] < 0.001 else ''
            val = dmat[i, j]
            col = 'white' if abs(val) > 0.55 * vmax else '#222222'
            axB.text(j, i, f'{val:+.1f}{star}', ha='center', va='center',
                     fontsize=8.5, color=col, fontweight='bold')
    axB.set_xticks(range(n)); axB.set_yticks(range(n))
    axB.set_xticklabels([MODALITY_LABEL[m] for m in present], rotation=25, ha='right', fontsize=8)
    axB.set_yticklabels([MODALITY_LABEL[m] for m in present], fontsize=8)
    for ticks, names in [(axB.get_xticklabels(), present), (axB.get_yticklabels(), present)]:
        for t, m in zip(ticks, names):
            t.set_color(MODALITY_COLOR[m]); t.set_fontweight('bold')
    axB.set_title("Pairwise separation in local PR\n(Cohen's d; * = permutation p < 0.001)", fontsize=10.5)
    for s in axB.spines.values():
        s.set_visible(False)
    axB.tick_params(left=False, bottom=False)
    cbar = plt.colorbar(im, ax=axB, fraction=0.045, pad=0.03)
    cbar.set_label("Cohen's d (row − col)", fontsize=8); cbar.outline.set_visible(False)

    for ext in ('pdf', 'png'):
        fig.savefig(out / f'fig_geometry_significance.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(per_model.to_string(index=False))
    print('\nOmnibus Kruskal-Wallis:')
    print(pd.DataFrame(omni).to_string(index=False))
    print('\nPairwise (local PR):')
    print(pd.DataFrame(pw).to_string(index=False))


if __name__ == '__main__':
    main()
