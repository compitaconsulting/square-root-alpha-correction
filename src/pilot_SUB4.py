"""
SUB4 pilot: does the choice of cross-instrument
score matter under the true-score criterion, and does it survive nonlinearity,
skew or floor effects, unequal loadings, and estimated alpha?

For each condition and replication:
  scores: z, kelley (alpha*z), sqrt_alpha (sqrt(alpha_hat)*z),
          sqrt_oracle (sqrt(r_true)*z, r_true = var(T)/var(X), the exact
          reliability of the sum score) to isolate the effect of using alpha.
  metrics:
    cal_k    = slope of zT_k on c_k (ideal 1)
    cal_gap  = |cal_1 - cal_2|  (level comparison: both calibrated alike)
    agree    = share of people for whom sign(c1 - c2) equals sign(zT1 - zT2)
    rmse_d   = RMSE of (c1 - c2) against (zT1 - zT2)
    flip_vs_z = share of people whose sign(c1 - c2) differs from the raw-z sign
"""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

from generator_SUB4 import generate

N_REPS = 200


def alpha_hat(items):
    p = items.shape[1]
    iv = items.var(axis=0, ddof=1).sum()
    tv = items.sum(axis=1).var(ddof=1)
    return max((p / (p - 1)) * (1 - iv / tv), 0.01)


def zs(x):
    return (x - x.mean()) / x.std(ddof=1)


def slope(y, x):
    return np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)


SPEC = lambda om, **kw: dict(omega=om, p=8, points=7, **kw)
UNEQ = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

CONDITIONS = {
    'baseline':        (SPEC(0.60), SPEC(0.90)),
    'difficulty_diff': (SPEC(0.60, shift=1.0), SPEC(0.90, shift=-1.0)),
    'floor_ceiling':   (SPEC(0.60, shift=1.8), SPEC(0.90, shift=-1.8)),
    'unequal_loadings': (SPEC(0.60, pattern=UNEQ), SPEC(0.90, pattern=UNEQ)),
    'sym_baseline':    (SPEC(0.75), SPEC(0.75)),
    'small_gap':       (SPEC(0.75), SPEC(0.85)),
}


def run(N, rho, name, specs, tag):
    rows = []
    for rep in range(N_REPS):
        d = generate(N, rho, specs[0], specs[1], rep, tag)
        zT1, zT2 = zs(d['T1']), zs(d['T2'])
        z1, z2 = zs(d['total1']), zs(d['total2'])
        a1, a2 = alpha_hat(d['items1']), alpha_hat(d['items2'])
        r1 = d['T1'].var(ddof=1) / d['total1'].var(ddof=1)
        r2 = d['T2'].var(ddof=1) / d['total2'].var(ddof=1)
        sc = {
            'z': (z1, z2),
            'kelley': (a1 * z1, a2 * z2),
            'sqrt_alpha': (np.sqrt(a1) * z1, np.sqrt(a2) * z2),
            'sqrt_oracle': (np.sqrt(r1) * z1, np.sqrt(r2) * z2),
        }
        true_diff = zT1 - zT2
        ref_sign = np.sign(z1 - z2)
        row = dict(condition=name, N=N, rho=rho, rep=rep, alpha1=a1, alpha2=a2,
                   rtrue1=r1, rtrue2=r2)
        for m, (c1, c2) in sc.items():
            cal1, cal2 = slope(zT1, c1), slope(zT2, c2)
            diff = c1 - c2
            row[f'{m}_cal_gap'] = abs(cal1 - cal2)
            row[f'{m}_cal1'] = cal1
            row[f'{m}_cal2'] = cal2
            row[f'{m}_agree'] = np.mean(np.sign(diff) == np.sign(true_diff))
            row[f'{m}_rmse_d'] = np.sqrt(np.mean((diff - true_diff) ** 2))
            row[f'{m}_flip_vs_z'] = np.mean(np.sign(diff) != ref_sign)
        rows.append(row)
    return rows


if __name__ == '__main__':
    all_rows = []
    tag = 0
    for name, specs in CONDITIONS.items():
        for N in (300, 1000):
            for rho in (0.3, 0.7):
                all_rows += run(N, rho, name, specs, tag)
                tag += 1
    df = pd.DataFrame(all_rows)
    df.to_csv(RES / 'pilot_results_SUB4.csv', index=False)

    methods = ['z', 'kelley', 'sqrt_alpha', 'sqrt_oracle']
    g = df.groupby('condition')
    print('Mean calibration gap |cal1 - cal2| (lower = more level comparison)')
    print(g[[f'{m}_cal_gap' for m in methods]].mean().round(3).to_string())
    print('\nMean sign agreement with true standing difference (higher = better)')
    print(g[[f'{m}_agree' for m in methods]].mean().round(3).to_string())
    print('\nMean RMSE of score difference vs true difference (lower = better)')
    print(g[[f'{m}_rmse_d' for m in methods]].mean().round(3).to_string())
    print('\nShare of people whose higher-on-which-instrument call differs from raw z')
    print(g[[f'{m}_flip_vs_z' for m in methods[1:]]].mean().round(4).to_string())
    print('\nMean alpha_hat vs exact reliability of sum score (instrument 1, 2)')
    print(g[['alpha1', 'rtrue1', 'alpha2', 'rtrue2']].mean().round(3).to_string())
