"""
SUB4 pilot 2: harder conditions.

Conditions chosen to stress the correction, especially where alpha is a poor
reliability estimate:
  few_items_4, few_items_3 : p = 4 or 3 items
  two_category, three_cat  : dichotomous or 3-point items
  multidim_stable          : both instruments have a second replicable
                             dimension (alpha underestimates reliability)
  transient_corr           : correlated transient errors within clusters
                             (alpha overestimates reliability)
  opposite_alpha_bias      : instrument 1 stable, instrument 2 transient, so
                             alpha errs in opposite directions
  combined_stress          : p = 4, 3 categories, floor effect, transient
Same metrics as pilot_SUB4.py; adds alpha bias (alpha_hat minus exact
reliability of the sum score) so the link between alpha error and
miscalibration is visible.
"""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

from pilot_SUB4 import run

TAG_OFFSET = 1000


def S(om, **kw):
    d = dict(omega=om, p=8, points=7)
    d.update(kw)
    return d


CONDITIONS = {
    'few_items_4':  (S(0.60, p=4), S(0.90, p=4)),
    'few_items_3':  (S(0.60, p=3), S(0.90, p=3)),
    'two_category': (S(0.60, points=2), S(0.90, points=2)),
    'three_cat':    (S(0.60, points=3), S(0.90, points=3)),
    'multidim_stable': (S(0.60, cluster_mode='stable', cluster_frac=0.5),
                        S(0.90, cluster_mode='stable', cluster_frac=0.5)),
    'transient_corr': (S(0.60, cluster_mode='transient', cluster_frac=0.5),
                       S(0.90, cluster_mode='transient', cluster_frac=0.5)),
    'opposite_alpha_bias': (S(0.60, cluster_mode='stable', cluster_frac=0.5),
                            S(0.90, cluster_mode='transient', cluster_frac=0.5)),
    'combined_stress': (S(0.60, p=4, points=3, shift=1.0, cluster_mode='transient', cluster_frac=0.5),
                        S(0.90, p=4, points=3, shift=-1.0, cluster_mode='transient', cluster_frac=0.5)),
}

if __name__ == '__main__':
    rows = []
    tag = TAG_OFFSET
    for name, specs in CONDITIONS.items():
        for N in (300, 1000):
            for rho in (0.3, 0.7):
                rows += run(N, rho, name, specs, tag)
                tag += 1
    df = pd.DataFrame(rows)
    df['alpha_bias1'] = df['alpha1'] - df['rtrue1']
    df['alpha_bias2'] = df['alpha2'] - df['rtrue2']
    df.to_csv(RES / 'pilot2_results_SUB4.csv', index=False)

    methods = ['z', 'kelley', 'sqrt_alpha', 'sqrt_oracle']
    g = df.groupby('condition', sort=False)
    print('Mean calibration gap |cal1 - cal2| (lower = more level comparison)')
    print(g[[f'{m}_cal_gap' for m in methods]].mean().round(3).to_string())
    print('\nMean sign agreement with true standing difference (higher = better)')
    print(g[[f'{m}_agree' for m in methods]].mean().round(3).to_string())
    print('\nShare of people whose call differs from raw z')
    print(g[[f'{m}_flip_vs_z' for m in methods[1:]]].mean().round(4).to_string())
    print('\nAlpha_hat, exact reliability of sum score, and alpha bias (instruments 1, 2)')
    print(g[['alpha1', 'rtrue1', 'alpha_bias1', 'alpha2', 'rtrue2', 'alpha_bias2']].mean().round(3).to_string())
