"""
17_eval_power_analysis.py

Quantifies what the n=9 single-modality headline can and cannot support, and
sizes the expanded question set.

Reviewer 1, comment 12 and Reviewer 2, comment 3: the strongest reported
result (Cohen's d = 1.10, p = 0.031) rests on only nine single-modality
questions; the sample is too small to be confident. This script:

  1. Puts a 95% CI on the observed paired Cohen's d via the noncentral-t
     method (df = n-1, ncp = d*sqrt(n)).
  2. Reports achieved power of the observed test.
  3. Computes the n needed for 80% and 90% power at a range of assumed true
     effect sizes, so the expanded single-modality count is justified rather
     than arbitrary.
  4. Projects the CI half-width at the planned expanded n.

When --run is supplied it reads the per-question single-modality deltas from a
completed eval run and recomputes d and its bootstrap CI directly; otherwise it
works from the reported (d, n).

Outputs
-------
  <out>/power_analysis.csv
  <out>/fig_power_analysis.{pdf,png}

Run (from reported numbers):
  python 17_eval_power_analysis.py --d_obs 1.10 --n_obs 9 --target_n 25 --out ./out
"""
from __future__ import annotations

import argparse
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import nct, t as tdist

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
for _noisy in ('matplotlib', 'fontTools', 'PIL'):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


def paired_power(d_true: float, n: int, alpha: float = 0.05) -> float:
    if n < 2:
        return float('nan')
    df = n - 1
    ncp = d_true * np.sqrt(n)
    tcrit = tdist.ppf(1 - alpha / 2, df)
    return float(nct.sf(tcrit, df, ncp) + nct.cdf(-tcrit, df, ncp))


def d_ci_nct(d_obs: float, n: int, conf: float = 0.95) -> tuple[float, float]:
    """95% CI on paired Cohen's d via noncentral-t inversion."""
    df = n - 1
    t_obs = d_obs * np.sqrt(n)
    a = (1 - conf) / 2

    def solve(target_tail, hi):
        # find ncp such that P(T <= t_obs | ncp) = target_tail
        lo_b, hi_b = -50.0, 50.0
        for _ in range(200):
            mid = 0.5 * (lo_b + hi_b)
            c = nct.cdf(t_obs, df, mid)
            if c > target_tail:
                lo_b = mid
            else:
                hi_b = mid
        return 0.5 * (lo_b + hi_b)

    ncp_hi = solve(a, True)        # upper ncp -> cdf = a
    ncp_lo = solve(1 - a, False)   # lower ncp -> cdf = 1-a
    return ncp_lo / np.sqrt(n), ncp_hi / np.sqrt(n)


def required_n(d_true: float, target_power: float, alpha: float = 0.05,
               n_max: int = 400) -> int | None:
    for n in range(3, n_max + 1):
        if paired_power(d_true, n, alpha) >= target_power:
            return n
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--d_obs', type=float, default=1.10)
    p.add_argument('--n_obs', type=int, default=9)
    p.add_argument('--target_n', type=int, default=25,
                   help='Planned expanded single-modality count')
    p.add_argument('--run', default=None,
                   help='Optional eval run dir to recompute d from per-question deltas')
    p.add_argument('--out', default='./out')
    args = p.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    d_obs, n_obs = args.d_obs, args.n_obs
    if args.run:
        # Recompute from a real run if available
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from minijepa_eval_summary import resolve_run, load_scores, aggregate_judges
            from minijepa_eval_diagnostics import wide_aggregated, cohens_d_paired
            run = resolve_run(args.run)
            sc = aggregate_judges(load_scores(run))
            wide = wide_aggregated(sc)
            sm = wide[wide['category'] == 'single_modality']
            a = sm['dual_rag'].values; b = sm['ae_only'].values
            res = cohens_d_paired(a, b)
            d_obs, n_obs = res['d'], res['n']
            print(f'Recomputed from {run.name}: d={d_obs:.3f}, n={n_obs}')
        except Exception as e:
            print(f'Could not recompute from run ({e}); using reported numbers.')

    try:
        from matplotlib import rcParams
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from _style import apply_rc
        apply_rc()
    except Exception:
        pass

    logging.info(f'Computing d CI and power for d_obs={d_obs:.3f}, n_obs={n_obs}')
    ci_lo, ci_hi = d_ci_nct(d_obs, n_obs)
    pwr_obs = paired_power(d_obs, n_obs)

    logging.info('Building power grid and required-n table')
    grid = []
    for d_true in [0.4, 0.5, 0.6, 0.8, 1.0, d_obs]:
        grid.append({
            'd_true': round(d_true, 3),
            'power_at_n_obs': paired_power(d_true, n_obs),
            'power_at_target_n': paired_power(d_true, args.target_n),
            'n_for_80pct': required_n(d_true, 0.80),
            'n_for_90pct': required_n(d_true, 0.90),
        })
    grid_df = pd.DataFrame(grid)

    # CI half-width projection: simulate that d stays ~d_obs but n grows
    proj = []
    for n in [n_obs, 15, 20, args.target_n, 30, 40]:
        lo, hi = d_ci_nct(d_obs, n)
        proj.append({'n': n, 'd': d_obs, 'ci_lo': lo, 'ci_hi': hi,
                     'ci_halfwidth': (hi - lo) / 2, 'power': paired_power(d_obs, n)})
    proj_df = pd.DataFrame(proj)

    summary = pd.DataFrame([{
        'd_obs': d_obs, 'n_obs': n_obs,
        'd_ci_lo': ci_lo, 'd_ci_hi': ci_hi,
        'achieved_power': pwr_obs,
        'target_n': args.target_n,
        'power_at_target_n_same_d': paired_power(d_obs, args.target_n),
    }])
    summary.to_csv(out / 'power_analysis.csv', index=False)
    grid_df.to_csv(out / 'power_analysis_grid.csv', index=False)
    proj_df.to_csv(out / 'power_analysis_projection.csv', index=False)

    # --- figure ------------------------------------------------------------
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: observed d with CI against magnitude bands
    for lo_b, hi_b, lab, col in [(0, 0.2, 'trivial', '#EEEEEE'),
                                  (0.2, 0.5, 'small', '#DDE7F0'),
                                  (0.5, 0.8, 'medium', '#C9DBEA'),
                                  (0.8, 2.2, 'large', '#AFC9E0')]:
        axA.axhspan(lo_b, hi_b, color=col, zorder=0)
        axA.text(1.02, (lo_b + min(hi_b, 2.2)) / 2, lab, fontsize=7.5,
                 color='#666666', va='center')
    axA.errorbar([0], [d_obs], yerr=[[d_obs - ci_lo], [ci_hi - d_obs]],
                 fmt='o', ms=11, color='#D62728', ecolor='#D62728',
                 elinewidth=2.0, capsize=6, capthick=1.8, zorder=3)
    axA.axhline(0, color='#333333', lw=0.8)
    axA.set_xlim(-0.6, 1.2); axA.set_ylim(-0.6, 2.2)
    axA.set_xticks([])
    axA.set_ylabel("Paired Cohen's d (single-modality, AE+fleet vs AE-only)")
    axA.set_title(f'Observed effect: d = {d_obs:.2f}\n95% CI [{ci_lo:.2f}, {ci_hi:.2f}],  n = {n_obs}',
                  fontsize=10.5)

    # Panel B: power vs n
    ns = np.arange(5, 61)
    for d_true, col, ls in [(0.5, '#9467BD', '--'), (0.8, '#2CA02C', '-.'),
                            (d_obs, '#D62728', '-')]:
        axB.plot(ns, [paired_power(d_true, int(n)) for n in ns],
                 color=col, ls=ls, lw=1.8, label=f'true d = {d_true:.2f}')
    axB.axhline(0.80, color='#333333', lw=0.7, ls=':')
    axB.text(58, 0.815, '80% power', fontsize=7.5, ha='right', color='#333333')
    axB.axvline(n_obs, color='#888888', lw=0.9)
    axB.text(n_obs + 0.6, 0.06, f'current n = {n_obs}', fontsize=7.5, color='#666666', rotation=90, va='bottom')
    axB.axvline(args.target_n, color='#1F77B4', lw=0.9)
    axB.text(args.target_n + 0.6, 0.06, f'planned n = {args.target_n}', fontsize=7.5,
             color='#1F77B4', rotation=90, va='bottom')
    axB.set_xlabel('Single-modality question count (n)')
    axB.set_ylabel('Statistical power (alpha = 0.05, two-sided)')
    axB.set_title('Power vs sample size', fontsize=10.5)
    axB.legend(loc='lower right', fontsize=8)
    axB.set_ylim(0, 1.02)
    axB.grid(True, lw=0.5, color='#E2E2E2'); axB.set_axisbelow(True)

    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'fig_power_analysis.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)

    print('\n=== Summary ===')
    print(summary.to_string(index=False))
    print('\n=== Power grid ===')
    print(grid_df.to_string(index=False))
    print('\n=== CI half-width projection ===')
    print(proj_df.to_string(index=False))


if __name__ == '__main__':
    main()
