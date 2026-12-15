"""Score aligned embeddings, keeping published and measured values separate."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kruskal
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from fleet import source, HERE, AE, TARGETS, CHANNELS, labels

sys.path.insert(0, str(HERE / 'reference/figures'))
regions = source('14')
geo = source('12')
stats = source('16')
gain = source('15')
DIMS = [f'H{i:02}' for i in range(64)]


def aligned(df, file):
    keys = pd.read_parquet(file).set_index('patch_id', verify_integrity=True)
    if len(keys) != len(df) or not df.patch_id.isin(keys.index).all():
        raise ValueError(f'Mismatched patch IDs: {file}')
    x = keys.loc[df.patch_id, DIMS].to_numpy('float32')
    if not np.isfinite(x).all() or not x.std(0).any():
        raise ValueError(f'Invalid or collapsed embeddings: {file}')
    return x


def cca(x, y):
    # Canonical correlations from principal angles, discarding null directions.
    def basis(a):
        z = a.astype(float)
        u, s, _ = np.linalg.svd(z - z.mean(0), full_matrices=False)
        return u[:, s > s[0] * max(z.shape) * np.finfo(float).eps]
    return np.linalg.svd(basis(x).T @ basis(y), compute_uv=False)


def score(x, y, splits, trees, leaf=1, importance=False):
    scores, imps = [], []
    for tr, te in splits:
        if len(te) < 2 or np.ptp(y[te]) == 0:
            raise ValueError('Insufficient target variation within test fold')
        rf = RandomForestRegressor(n_estimators=trees, max_depth=12,
                                   min_samples_leaf=leaf, n_jobs=-1, random_state=42)
        rf.fit(x[tr], y[tr])
        scores.append(r2_score(y[te], rf.predict(x[te])))
        if importance:
            imps.append(permutation_importance(rf, x[te], y[te],
                         random_state=42, n_repeats=10).importances_mean)
    return np.array(scores), np.mean(imps, axis=0) if importance else None


def folds(d):
    blocks = np.floor(d.lon / 2).astype(int) * 1000 + np.floor(d.lat / 2).astype(int)
    reg = np.array([regions.conus_region(a, b) for a, b in zip(d.lat, d.lon)])
    if len(set(reg)) != 6:
        raise ValueError('All six regions must be present')
    return (list(KFold(5).split(d)), list(GroupKFold(5).split(d, groups=blocks)),
            list(LeaveOneGroupOut().split(d, groups=reg)), reg)


def heatmap(scores, out):
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(scores, cmap='viridis', vmin=min(0, scores.min().min()), vmax=1)
    ax.set_xticks(range(5), scores.columns, rotation=25, ha='right')
    ax.set_yticks(range(7), scores.index)
    for (i, j), v in np.ndenumerate(scores.values):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                color='white' if im.norm(v) < .55 else 'black')
    ax.set_title('Measured RF R² • five folds')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / 'skill.png', dpi=160)
    plt.close(fig)


@threadpool_limits.wrap(limits=1, user_api='blas')
def evaluate(root, trees=200, importance=False, probes=2000, draws=10000):
    stats.RNG = np.random.default_rng(20260603)
    gain.RNG = np.random.default_rng(20260603)
    df = labels(root)
    out = root / 'results'
    out.mkdir(exist_ok=True)
    ae = df[AE].to_numpy('float32')
    geo.Cfg.N_PROBES = probes
    summary, geometry, local, details, pairs = [], [], {}, [], []
    baseline = {}
    for name in CHANNELS:
        x = aligned(df, root / 'embeddings' / f'{name}.parquet')
        g = geo.global_covariance(x)
        p = geo.local_pca(x, df, g['eigvecs'])
        p.to_csv(out / f'{name}_local.csv', index=False)
        local[name] = p.local_pr.dropna().values
        mean, lo, hi = stats.bootstrap_ci_mean(local[name], B=draws)
        geometry.append(dict(sensor=name, global_pr=g['pr'], local_pr=mean,
            ci_low=lo, ci_high=hi, probes=len(p), n80=p.local_n80.mean(),
            intrinsic=np.nanmean(geo.intrinsic_dim_lb(x, 20))))
        np.savetxt(out / f'{name}_cca.csv', cca(x, ae), header='correlation', comments='')
        fold_rows = []
        for var in TARGETS.index:
            ok = np.isfinite(df[var].to_numpy(float))
            d = df.loc[ok]
            if len(d) < 200:
                raise ValueError(f'Need at least 200 usable rows for {var}')
            y = d[var].to_numpy('float32')
            a, h = ae[ok], x[ok]
            cv, spatial, holdout, reg = folds(d)
            if var not in baseline:
                baseline[var] = (score(a, y, cv, trees)[0], score(a, y, holdout, trees)[0])
            base, base_reg = baseline[var]
            skill, imp = score(h, y, cv, trees, 20, importance)
            block = score(h, y, spatial, trees, 20)[0]
            single = score(h, y, cv, trees)[0]
            joint = score(np.column_stack([a, h]), y, cv, trees)[0]
            held = score(h, y, holdout, trees)[0]
            for k in range(len(cv)):
                fold_rows.append(dict(variable=var, fold=k, r2_ae=base[k],
                    r2_hj=single[k], r2_joint=joint[k], skill=skill[k], blocked=block[k]))
            avg, low, high, _ = gain.paired_bootstrap_gain(joint, base, single, draws)
            rho, pv = spearmanr(h, y, axis=0)
            pd.DataFrame(dict(dim=DIMS, rho=rho[:-1,-1], p=pv[:-1,-1],
                              importance=imp)).to_csv(out / f'{name}_{var}.csv', index=False)
            ref = TARGETS.loc[var, name]
            summary.append(dict(sensor=name, variable=var, n=len(y), paper=ref,
                measured=skill.mean(), difference=skill.mean()-ref, blocked=block.mean(),
                ae=base.mean(), specialist=single.mean(), joint=joint.mean(),
                gain=joint.mean()-max(base.mean(), single.mean()),
                paired_gain=avg, paired_low=low, paired_high=high,
                positive_regions=int((held>0).sum()), median_region=np.median(held), ae_median_region=np.median(base_reg)))
            for i, (tr, te) in enumerate(holdout):
                details.append(dict(sensor=name, variable=var, region=reg[te[0]],
                    n=len(te), specialist=held[i], ae=base_reg[i]))
            pd.DataFrame(summary).to_csv(out / 'comparison.csv', index=False)
        pd.DataFrame(fold_rows).to_csv(out / f'{name}__joint_gain_folds.csv', index=False)
    for i, j in combinations(local, 2):
        a, b = local[i], local[j]
        pairs.append(dict(a=i, b=j, d=stats.cohens_d_unpaired(a, b),
                          p=stats.perm_test_diff_means(a, b, B=draws)))
    pd.DataFrame(pairs).to_csv(out / 'pairs.csv', index=False)
    pd.DataFrame(geometry).to_csv(out / 'geometry.csv', index=False)
    pd.DataFrame(details).to_csv(out / 'regions.csv', index=False)
    kw = kruskal(*local.values())
    pd.DataFrame([dict(n=len(df), trees=trees, draws=draws, kruskal=kw.statistic,
                       p=kw.pvalue)]).to_csv(out / 'run.csv', index=False)
    measured = pd.DataFrame(summary).pivot(index='variable', columns='sensor', values='measured')
    heatmap(measured.loc[TARGETS.index, TARGETS.columns], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--importance', action='store_true')
    args = parser.parse_args()
    evaluate(args.root, importance=args.importance)
