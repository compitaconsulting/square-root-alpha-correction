"""
SUB4 exponent sweep: which exponent of reliability minimizes the
cross-instrument calibration gap, and the conditional-unbiasedness gap, once
reliability must be estimated with alpha?

Score family: c_k = alpha_hat_k ** g * z_k, with g the exponent
(g = 0 raw z, 1/2 square-root-alpha, -1/2 disattenuated, 1 Kelley in
observed-score units).

For linear rescalings the two slopes follow from two per-instrument slopes:
  calibration slope   s_k = slope(zT_k on z_k)    ->  slope(zT_k on c_k) = s_k / alpha_hat_k**g
  conditional slope   t_k = slope(z_k on zT_k)    ->  slope(c_k on zT_k) = t_k * alpha_hat_k**g
so every exponent is evaluated on the same replications at no extra cost.

Baseline scenario only (8 items, 7 categories, equal loadings), rho = 0.5,
500 replications per cell, three sample sizes, three reliability pairs.
Reports the mean absolute gap, the root mean squared gap, and the exponent
that minimizes each.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from generator_SUB4 import generate
from pilot_SUB4 import alpha_hat, zs, slope

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)

N_REPS = 500
GRID = np.round(np.arange(-0.5, 1.0001, 0.05), 2)
PAIRS = [(0.60, 0.90), (0.75, 0.85), (0.60, 0.75)]
NS = [100, 300, 1000]
TAG_OFFSET = 7000 + (int(RHO * 1000) if False else 0)


import sys
RHO = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5


def cell(N, o1, o2, tag):
    cal = np.zeros((N_REPS, len(GRID)))
    cond = np.zeros((N_REPS, len(GRID)))
    for rep in range(N_REPS):
        d = generate(N, RHO, dict(omega=o1, p=8, points=7), dict(omega=o2, p=8, points=7), rep, tag)
        a1, a2 = alpha_hat(d['items1']), alpha_hat(d['items2'])
        z1, z2 = zs(d['total1']), zs(d['total2'])
        zt1, zt2 = zs(d['T1']), zs(d['T2'])
        s1, s2 = slope(zt1, z1), slope(zt2, z2)
        t1, t2 = slope(z1, zt1), slope(z2, zt2)
        cal[rep] = np.abs(s1 / a1 ** GRID - s2 / a2 ** GRID)
        cond[rep] = np.abs(t1 * a1 ** GRID - t2 * a2 ** GRID)
    return cal, cond


if __name__ == '__main__':
    rows = []
    tag = TAG_OFFSET
    for (o1, o2) in PAIRS:
        for N in NS:
            cal, cond = cell(N, o1, o2, tag)
            tag += 1
            for name, M in (('calibration', cal), ('conditional', cond)):
                mean_gap = M.mean(axis=0)
                rms_gap = np.sqrt((M ** 2).mean(axis=0))
                rows.append(dict(pair=f'{o1}/{o2}', N=N, criterion=name,
                                 best_exp_mean=GRID[np.argmin(mean_gap)],
                                 best_exp_rms=GRID[np.argmin(rms_gap)],
                                 gap_at_best=mean_gap.min(),
                                 gap_at_half=mean_gap[np.where(GRID == (0.5 if name == 'calibration' else -0.5))[0][0]],
                                 gap_at_zero=mean_gap[np.where(GRID == 0.0)[0][0]]))
            pd.DataFrame({'exponent': GRID, 'cal_mean_gap': cal.mean(axis=0),
                          'cond_mean_gap': cond.mean(axis=0)}).assign(pair=f'{o1}/{o2}', N=N) \
                .to_csv(RES / f'exponent_curve_rho{RHO}_{o1}_{o2}_N{N}_SUB4.csv', index=False)
    out = pd.DataFrame(rows).assign(rho=RHO)
    out.to_csv(RES / f'exponent_sweep_summary_rho{RHO}_SUB4.csv', index=False)
    pd.set_option('display.width', 200)
    print(out.round(3).to_string(index=False))
