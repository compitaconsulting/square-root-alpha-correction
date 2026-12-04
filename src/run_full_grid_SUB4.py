"""
SUB4 full grid.

Design: 10 structural scenarios x 4 reliability pairs x 3 sample sizes x
2 rho levels = 240 cells, 500 replications each (120,000 datasets).
Cell tags are fixed by position in the full enumeration, so running the grid
in chunks gives identical data to running it at once.

Usage: python run_full_grid_SUB4.py <first_scenario_index> <last_scenario_index_exclusive>
Writes full_grid_SUB4_part_<a>_<b>.csv
"""

import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

import pilot_SUB4
from pilot_SUB4 import run

pilot_SUB4.N_REPS = 500
TAG_OFFSET = 5000
UNEQ = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
F = 0.3  # shared-cluster fraction for the correlated-error scenarios


def S(om, **kw):
    d = dict(omega=om, p=8, points=7)
    d.update(kw)
    return d


SCENARIOS = {
    'baseline':           lambda a, b: (S(a), S(b)),
    'unequal_loadings':   lambda a, b: (S(a, pattern=UNEQ), S(b, pattern=UNEQ)),
    'floor_ceiling':      lambda a, b: (S(a, shift=1.8), S(b, shift=-1.8)),
    'few_items_4':        lambda a, b: (S(a, p=4), S(b, p=4)),
    'three_cat':          lambda a, b: (S(a, points=3), S(b, points=3)),
    'stable_both':        lambda a, b: (S(a, cluster_mode='stable', cluster_frac=F),
                                        S(b, cluster_mode='stable', cluster_frac=F)),
    'transient_both':     lambda a, b: (S(a, cluster_mode='transient', cluster_frac=F),
                                        S(b, cluster_mode='transient', cluster_frac=F)),
    'transient_one_sided': lambda a, b: (S(a), S(b, cluster_mode='transient', cluster_frac=F)),
    'opposite_bias':      lambda a, b: (S(a, cluster_mode='stable', cluster_frac=F),
                                        S(b, cluster_mode='transient', cluster_frac=F)),
    'combined_stress':    lambda a, b: (S(a, p=4, points=3, shift=1.0, cluster_mode='transient', cluster_frac=F),
                                        S(b, p=4, points=3, shift=-1.0, cluster_mode='transient', cluster_frac=F)),
}
PAIRS = [(0.60, 0.90), (0.75, 0.85), (0.75, 0.75), (0.60, 0.75)]
N_LEVELS = [100, 300, 1000]
RHOS = [0.3, 0.7]


def all_cells():
    tag = TAG_OFFSET
    for si, (name, build) in enumerate(SCENARIOS.items()):
        for (a, b) in PAIRS:
            for N in N_LEVELS:
                for rho in RHOS:
                    yield si, name, build, a, b, N, rho, tag
                    tag += 1


if __name__ == '__main__':
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    rows = []
    for si, name, build, a, b, N, rho, tag in all_cells():
        if not (lo <= si < hi):
            continue
        specs = build(a, b)
        r = run(N, rho, name, specs, tag)
        for x in r:
            x['scenario'], x['omega1'], x['omega2'] = name, a, b
        rows += r
        print(f'{name} ({a},{b}) N={N} rho={rho} done', flush=True)
    pd.DataFrame(rows).to_csv(RES / f'full_grid_SUB4_part_{lo}_{hi}.csv', index=False)
    print('wrote', len(rows), 'rows')
