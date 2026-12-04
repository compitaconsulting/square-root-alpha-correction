"""
SUB4 conditional bias across the latent continuum.

The slope-based gaps of Sections 3 and 4 summarize a comparison with one number.
This script asks whether the comparison is level in each region of the scale.

Regions: four percentile regions defined within each instrument (bottom 15%,
15 to 50%, 50 to 85%, top 15%; about -1, 0, +1 SD under normality). Percentile
regions keep every region populated when floor or ceiling effects skew a score.
(A first version used fixed cut points at -1, 0, 1 and left empty regions in the
skewed scenarios; it also confounded the comparison with the different spread of
the scores, so it was replaced.)

Calibration residual in score-percentile region R, for instrument k:
    e_k(R) = E[zeta_k - c_k | c_k in R]      (zero everywhere = calibrated)
    D_cal(R) = e_1(R) - e_2(R)
Conditional-unbiasedness residual in true-standing-percentile region R:
    u_k(R) = E[c_k - zeta_k | zeta_k in R]   (zero everywhere = unbiased)
    D_cond(R) = u_1(R) - u_2(R)

Scores: raw z; Kelley (alpha*z); square-root with alpha; square-root with exact
reliability (oracle); disattenuated with alpha; disattenuated with exact reliability.

Usage: python conditional_bias_SUB4.py <scenario> [<scenario> ...]
Output: results/conditional_bias_<scenario>_SUB4.csv (one row per rep x metric x
score x region).  Seeds follow generator_SUB4.BASE_SEED_SUB4 with tag offset 9000.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

from generator_SUB4 import generate
from pilot_SUB4 import alpha_hat, zs

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)

UNEQ = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
F = 0.3


def S(om, **kw):
    d = dict(omega=om, p=8, points=7)
    d.update(kw)
    return d


SCENARIOS = {
    'baseline':        lambda a, b: (S(a), S(b)),
    'unequal_loadings': lambda a, b: (S(a, pattern=UNEQ), S(b, pattern=UNEQ)),
    'floor_ceiling':   lambda a, b: (S(a, shift=1.8), S(b, shift=-1.8)),
    'transient_both':  lambda a, b: (S(a, cluster_mode='transient', cluster_frac=F),
                                     S(b, cluster_mode='transient', cluster_frac=F)),
    'combined_stress': lambda a, b: (S(a, p=4, points=3, shift=1.0, cluster_mode='transient', cluster_frac=F),
                                     S(b, p=4, points=3, shift=-1.0, cluster_mode='transient', cluster_frac=F)),
}
PAIRS = [(0.60, 0.90), (0.75, 0.85)]
NS = [300, 1000]
RHOS = [0.3, 0.7]
N_REPS = 200
TAG_OFFSET = 9000
PROBS = [0.15, 0.50, 0.85]
REGIONS = ['bottom 15%', '15-50%', '50-85%', 'top 15%']


def region_means(target, by):
    """Mean of `target` within each region of `by` (nan when a region is empty)."""
    idx = np.digitize(by, np.quantile(by, PROBS), right=True)
    return np.array([target[idx == r].mean() if np.any(idx == r) else np.nan for r in range(4)])


def one(N, rho, specs, tag, rep):
    d = generate(N, rho, specs[0], specs[1], rep, tag)
    z = [zs(d['total1']), zs(d['total2'])]
    zt = [zs(d['T1']), zs(d['T2'])]
    a = [alpha_hat(d['items1']), alpha_hat(d['items2'])]
    r = [d['T1'].var(ddof=1) / d['total1'].var(ddof=1), d['T2'].var(ddof=1) / d['total2'].var(ddof=1)]
    out = []
    versions = {
        'raw_z': [1.0, 1.0],
        'kelley': [a[0], a[1]],
        'sqrt_alpha': [np.sqrt(a[0]), np.sqrt(a[1])],
        'sqrt_exact': [np.sqrt(r[0]), np.sqrt(r[1])],
        'disatten_alpha': [1 / np.sqrt(a[0]), 1 / np.sqrt(a[1])],
        'disatten_exact': [1 / np.sqrt(r[0]), 1 / np.sqrt(r[1])],
    }
    for name, w in versions.items():
        c = [w[0] * z[0], w[1] * z[1]]
        e = [region_means(zt[k] - c[k], c[k]) for k in (0, 1)]
        u = [region_means(c[k] - zt[k], zt[k]) for k in (0, 1)]
        for k in range(4):
            out.append(('calibration', name, REGIONS[k], e[0][k] - e[1][k], e[0][k], e[1][k]))
            out.append(('conditional', name, REGIONS[k], u[0][k] - u[1][k], u[0][k], u[1][k]))
    return out


if __name__ == '__main__':
    names = sys.argv[1:]
    tag = TAG_OFFSET
    for sc, build in SCENARIOS.items():
        rows = []
        for (a, b) in PAIRS:
            for N in NS:
                for rho in RHOS:
                    if sc in names:
                        specs = build(a, b)
                        for rep in range(N_REPS):
                            for (metric, score, region, D, E1, E2) in one(N, rho, specs, tag, rep):
                                rows.append((sc, f'{a}/{b}', N, rho, rep, metric, score, region, D, E1, E2))
                    tag += 1
        if rows:
            pd.DataFrame(rows, columns=['scenario', 'pair', 'N', 'rho', 'rep', 'metric', 'score',
                                        'region', 'D', 'E1', 'E2']).to_csv(RES / f'conditional_bias_{sc}_SUB4.csv', index=False)
            print('wrote', sc, len(rows), flush=True)
