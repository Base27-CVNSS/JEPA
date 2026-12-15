"""
14_holdout_region_eval.py

Leave-one-CONUS-region-out evaluation, addressing the information-leakage and
geographic-generalization comments.

Reviewer 1, comments 4 and 5; Reviewer 2 (fairness/generalization): the
per-variable R^2 in the paper (Figure 2, Figure 5) come from random k-fold
cross-validation over spatially autocorrelated patches. Because train and test
patches can sit next to each other, random CV can read partly as information
preservation rather than geographic generalization, especially for the near-
passthrough variables (elevation under Topo-Soil, temperature under MODIS-
Thermal). This script re-runs the predictive evaluation under a hard spatial
protocol: each fold holds out one entire CONUS region, trains on the other
five, and tests on the held-out region. The drop from random-CV R^2 to
region-holdout R^2 is the honest measure of how much each Mini-JEPA generalizes
across geography rather than memorizing local structure.

It reuses the region definition from agent/minijepa_query_sets.py so the
geographic blocks match the rest of the project, and the RF hyperparameters
from script 13 so the only thing that changes is the CV protocol.

Inputs (workstation)
  data/hydrojepa/labels.parquet                 patch_id, lon, lat, A00..A63, env vars
  <faiss_index>/<modality>.npy + _keys.parquet  mean-pooled 64-d Mini-JEPA embeddings
  <faiss_index>/alphaearth.npy (optional)       else AE pulled from A00..A63

Outputs
  reports/holdout_region/holdout_region_r2.csv          per (variable, feature_set): random vs region-holdout R^2
  reports/holdout_region/holdout_region_per_fold.csv     per held-out region R^2
  reports/holdout_region/fig_holdout_region.{pdf,png}    companion figure
  reports/holdout_region/fig_holdout_region_design.{pdf,png}  the geographic blocks

Run:
  python 14_holdout_region_eval.py --faiss_index ../AlphaDroughts/.../faiss_index --out reports/holdout_region
  python 14_holdout_region_eval.py --design_only --out reports/holdout_region   # just the block map
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend: avoids Tk "main thread is not in main loop" crashes under WSL + sklearn parallel workers
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import r2_score

try:
    from tqdm import tqdm
except ImportError:  # graceful fallback if tqdm is unavailable
    def tqdm(it=None, **kw):
        return it if it is not None else iter(())

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
for _noisy in ('matplotlib', 'fontTools', 'PIL'):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style import (
    apply_rc, add_conus_basemap, MODALITY_ORDER, MODALITY_LABEL,
    MODALITY_COLOR, AE_COLOR, ENVVAR_LABEL, ENVVAR_ORDER, STRONGEST_VAR,
)

REGIONS = ['Pacific_NW', 'Mountain_West', 'Great_Plains',
           'Northeast', 'Southeast', 'Southwest']
REGION_COLOR = {
    'Pacific_NW':    '#4C78A8', 'Mountain_West': '#72B7B2',
    'Great_Plains':  '#54A24B', 'Northeast':     '#EECA3B',
    'Southeast':     '#E45756', 'Southwest':     '#B279A2',
}

RF_KW = dict(n_estimators=200, max_depth=12, n_jobs=-1, random_state=42)
ENV_VARS = ENVVAR_ORDER


def conus_region(lat: float, lon: float) -> str:
    """Identical to agent/minijepa_query_sets._conus_region."""
    if lon < -115:
        return 'Pacific_NW' if lat > 42 else 'Southwest'
    if lon < -100:
        if lat > 40:
            return 'Mountain_West'
        return 'Great_Plains' if lat > 32 else 'Southwest'
    if lon < -85:
        return 'Great_Plains' if lat > 40 else 'Southeast'
    return 'Northeast' if lat > 37 else 'Southeast'


def load_labels(data_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(data_dir / 'labels.parquet')
    df['patch_id'] = df['patch_id'].astype(str)
    df['region'] = [conus_region(la, lo) for la, lo in zip(df['lat'], df['lon'])]
    return df


def load_modality_emb(faiss_index: Path, modality: str, labels: pd.DataFrame
                      ) -> tuple[np.ndarray, pd.DataFrame] | None:
    npy = faiss_index / f'{modality}.npy'
    keys = faiss_index / f'{modality}_keys.parquet'
    if not (npy.exists() and keys.exists()):
        return None
    emb = np.load(npy)
    k = pd.read_parquet(keys)
    k['patch_id'] = k['patch_id'].astype(str)
    k['row'] = np.arange(len(k))
    merged = labels.merge(k[['patch_id', 'row']], on='patch_id', how='inner')
    return emb[merged['row'].values], merged


def load_ae(faiss_index: Path, labels: pd.DataFrame):
    """Return (ae_embeddings, aligned_labels). When alphaearth.npy is present its
    keys are inner-joined to labels, so the returned labels must be used for y
    and groups (they can be fewer rows than the full labels table)."""
    npy = faiss_index / 'alphaearth.npy'
    if npy.exists() and (faiss_index / 'alphaearth_keys.parquet').exists():
        keys = pd.read_parquet(faiss_index / 'alphaearth_keys.parquet')
        keys['patch_id'] = keys['patch_id'].astype(str)
        keys['row'] = np.arange(len(keys))
        m = labels.merge(keys[['patch_id', 'row']], on='patch_id', how='inner')
        return np.load(npy)[m['row'].values], m
    ae_cols = [f'A{i:02d}' for i in range(64)]
    return labels[ae_cols].values, labels


def eval_feature_set(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Random 5-fold CV vs leave-one-region-out CV.

    The region holdout is done with an explicit GroupKFold loop so the held-out
    region of each fold is known exactly (cross_val_score returns folds in an
    order driven by group size, not sorted region, so it cannot be relabelled
    safely afterwards). Reports both mean and MEDIAN holdout R^2; the median is
    the value to cite, because leave-one-region-out forces extrapolation for
    range-bounded variables (elevation, temperature) and a single extreme region
    (Mountain_West, Pacific_NW) can drive the mean far negative.
    """
    ok = np.isfinite(y)
    X, y, groups = X[ok], y[ok], groups[ok]
    Xf = X.astype('float32')

    rand = cross_val_score(RandomForestRegressor(**RF_KW), Xf, y, cv=5, scoring='r2')

    n_groups = len(np.unique(groups))
    gkf = GroupKFold(n_splits=min(n_groups, len(REGIONS)))
    region_r2: dict[str, float] = {}
    for tr, te in gkf.split(Xf, y, groups):
        held = np.unique(groups[te])
        region = held[0] if len(held) == 1 else '+'.join(map(str, sorted(held)))
        m = RandomForestRegressor(**RF_KW)
        m.fit(Xf[tr], y[tr])
        region_r2[region] = float(r2_score(y[te], m.predict(Xf[te])))

    hold = np.array(list(region_r2.values()), dtype=float)
    return dict(
        r2_random=float(rand.mean()), r2_random_std=float(rand.std()),
        r2_holdout_mean=float(hold.mean()), r2_holdout_std=float(hold.std()),
        r2_holdout_median=float(np.median(hold)),
        n_pos=int((hold > 0).sum()), n_regions=len(hold),
        region_r2=region_r2,
    )


def make_design_map(labels: pd.DataFrame, out: Path):
    apply_rc()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    add_conus_basemap(ax, land=True, states=True)
    for r in REGIONS:
        sub = labels[labels['region'] == r]
        ax.scatter(sub['lon'], sub['lat'], s=3, c=REGION_COLOR[r],
                   alpha=0.55, edgecolors='none', label=f'{r}  (n={len(sub)})')
    ax.legend(loc='lower left', fontsize=7.5, markerscale=2.5, ncol=2,
              frameon=True, framealpha=0.9)
    ax.set_title('Leave-one-region-out blocks: each fold holds out one region,\n'
                 'trains on the other five', fontsize=10.5)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'fig_holdout_region_design.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_results_fig(res: pd.DataFrame, out: Path):
    apply_rc()
    variables = [v for v in ENV_VARS if v in res['variable'].values]
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    y = np.arange(len(variables))[::-1]
    bw = 0.26
    for yi, v in zip(y, variables):
        sub = res[res['variable'] == v]
        ae = sub[sub.feature_set == 'AE'].iloc[0]
        hj = sub[sub.feature_set == 'best_minijepa'].iloc[0]
        col = MODALITY_COLOR.get(hj['modality'], '#888')
        # random CV (faint) vs region-holdout MEDIAN (solid), AE and best Mini-JEPA
        ax.barh(yi + bw, ae['r2_random'], height=bw, color=AE_COLOR, alpha=0.30, zorder=2)
        ax.barh(yi + bw, max(ae['r2_holdout_median'], 0), height=bw, color=AE_COLOR,
                alpha=0.9, zorder=3)
        ax.barh(yi - bw, hj['r2_random'], height=bw, color=col, alpha=0.30, zorder=2)
        ax.barh(yi - bw, max(hj['r2_holdout_median'], 0), height=bw, color=col,
                alpha=0.9, zorder=3)
        # label held-out skill and how many regions stayed positive
        ax.text(max(hj['r2_random'], 0.02) + 0.01, yi - bw,
                f"median {hj['r2_holdout_median']:+.2f}  ({hj['n_pos_regions']}/{hj['n_regions']} regions +)",
                va='center', fontsize=7.5, color=col)
        ax.text(max(ae['r2_random'], 0.02) + 0.01, yi + bw,
                f"median {ae['r2_holdout_median']:+.2f}",
                va='center', fontsize=7.5, color=AE_COLOR)
    ax.set_yticks(y); ax.set_yticklabels([ENVVAR_LABEL[v] for v in variables])
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('R^2  (faint = random 5-fold, solid = region-holdout median; negatives clipped to 0)')
    ax.set_title('Does predictive skill survive a hard geographic holdout?\n'
                 'AlphaEarth (grey) and best Mini-JEPA (modality color) per variable',
                 fontsize=10.5)
    ax.grid(True, axis='x', lw=0.5, color='#E2E2E2'); ax.set_axisbelow(True)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'fig_holdout_region.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/hydrojepa')
    p.add_argument('--faiss_index', default=None,
                   help='Dir with <modality>.npy + _keys.parquet (and alphaearth.npy)')
    p.add_argument('--out', default='reports/holdout_region')
    p.add_argument('--design_only', action='store_true',
                   help='Only draw the region-block design map (no RF run)')
    args = p.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(Path(args.data_dir))

    make_design_map(labels, out)
    if args.design_only:
        print('Design map written. Region counts:')
        print(labels['region'].value_counts().to_string())
        return

    if not args.faiss_index:
        sys.exit('Provide --faiss_index for the full run, or use --design_only.')
    faiss_index = Path(args.faiss_index)

    logging.info(f'Loaded {len(labels)} patches across {labels["region"].nunique()} regions')
    logging.info(f'Region counts:\n{labels["region"].value_counts().to_string()}')

    rows, per_fold_rows = [], []

    def record_fold_rows(variable, modality, region_r2):
        for region, val in region_r2.items():
            per_fold_rows.append({'variable': variable, 'modality': modality,
                                  'fold_region': region, 'r2_holdout_fold': val})

    def result_row(variable, feature_set, modality, r):
        return {'variable': variable, 'feature_set': feature_set, 'modality': modality,
                'r2_random': r['r2_random'], 'r2_random_std': r['r2_random_std'],
                'r2_holdout_mean': r['r2_holdout_mean'], 'r2_holdout_std': r['r2_holdout_std'],
                'r2_holdout_median': r['r2_holdout_median'],
                'n_pos_regions': r['n_pos'], 'n_regions': r['n_regions']}

    # AlphaEarth feature set (use AE-aligned labels for y/groups), per-fold recorded
    ae_X, ae_labels = load_ae(faiss_index, labels)
    ae_groups = ae_labels['region'].values
    logging.info(f'AlphaEarth features: {ae_X.shape[0]} rows x {ae_X.shape[1]} dims')
    for v in tqdm(ENV_VARS, desc='AE feature set', unit='var'):
        r = eval_feature_set(ae_X, ae_labels[v].values, ae_groups)
        record_fold_rows(v, 'alphaearth', r['region_r2'])
        rows.append(result_row(v, 'AE', 'alphaearth', r))

    # Load per-modality embeddings
    emb_cache = {}
    for m in MODALITY_ORDER:
        loaded = load_modality_emb(faiss_index, m, labels)
        if loaded is not None:
            emb_cache[m] = loaded
            logging.info(f'Loaded {MODALITY_LABEL[m]} embeddings: {loaded[0].shape[0]} rows')
        else:
            logging.warning(f'No embeddings found for {m} in {faiss_index}')

    # Every (variable, modality) evaluated; per-fold recorded for all so the
    # full contrast (matched specialist vs the rest) is available downstream.
    # The summary row per variable is the best Mini-JEPA by RANDOM-CV skill, so
    # the holdout table lines up with the best-model assignment used in Fig 5.
    total = len(ENV_VARS) * len(emb_cache)
    pbar = tqdm(total=total, desc='Mini-JEPA region holdout', unit='fit')
    for v in ENV_VARS:
        best = None
        for m, (Xm, merged) in emb_cache.items():
            r = eval_feature_set(Xm, merged[v].values, merged['region'].values)
            record_fold_rows(v, m, r['region_r2'])
            if best is None or r['r2_random'] > best[1]['r2_random']:
                best = (m, r)
            pbar.set_postfix_str(
                f'{v[:10]} / {MODALITY_LABEL[m]}: holdout median={r["r2_holdout_median"]:.2f}')
            pbar.update(1)
        if best:
            rows.append(result_row(v, 'best_minijepa', best[0], best[1]))
    pbar.close()

    res = pd.DataFrame(rows)
    res.to_csv(out / 'holdout_region_r2.csv', index=False)
    pd.DataFrame(per_fold_rows).to_csv(out / 'holdout_region_per_fold.csv', index=False)
    make_results_fig(res, out)
    logging.info(f'Wrote results to {out}')
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
