"""
SUB4 sensitivity sweep: where does the sqrt-alpha correction stop beating
raw z as alpha becomes a biased reliability estimate?

The shared-cluster fraction f (share of each item's residual variance that
is shared within item clusters) is swept from 0 to 0.6 in three scenarios:
  A both_transient : both instruments have transient correlated errors
                     (alpha overestimates reliability in both)
  B opposite       : instrument 1 has a stable second dimension, instrument 2
                     has transient errors (alpha errs in opposite directions)
  C one_sided      : only instrument 2 has transient errors (instrument 1 clean)
at two reliability pairs. Metric: calibration gap |cal1 - cal2| (lower is
more level), as in pilot_SUB4.py. Also reports the DIFFERENTIAL alpha bias
(alpha bias of instrument 1 minus instrument 2), which is the quantity the
comparison actually depends on.

Fixed N = 500, rho from argv (0.3 or 0.7; rerun of the 0.5 sweep at grid levels), 200 replications per cell (a sweep, not a full grid).
"""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

from pilot_SUB4 import run

FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
PAIRS = {'large_gap': (0.60, 0.90), 'small_gap': (0.75, 0.85)}
TAG_OFFSET = 2000 + 100


def S(om, mode, f):
    d = dict(omega=om, p=8, points=7)
    if mode is not None and f > 0:
        d.update(cluster_mode=mode, cluster_frac=f)
    return d


SCENARIOS = {
    'A_both_transient': lambda o1, o2, f: (S(o1, 'transient', f), S(o2, 'transient', f)),
    'B_opposite':       lambda o1, o2, f: (S(o1, 'stable', f), S(o2, 'transient', f)),
    'C_one_sided':      lambda o1, o2, f: (S(o1, None, 0), S(o2, 'transient', f)),
}

import sys
if __name__ == '__main__':
    RHO = float(sys.argv[1]); only = sys.argv[2]
    rows = []
    tag = TAG_OFFSET
    for sc, build in SCENARIOS.items():
        if sc != only:
            tag += len(PAIRS) * len(FRACS); continue
        for pname, (o1, o2) in PAIRS.items():
            for f in FRACS:
                specs = build(o1, o2, f)
                r = run(500, RHO, f'{sc}|{pname}|{f}', specs, tag)
                for x in r:
                    x['scenario'], x['pair'], x['frac'] = sc, pname, f
                rows += r
                tag += 1
    df = pd.DataFrame(rows)
    df['alpha_bias1'] = df['alpha1'] - df['rtrue1']
    df['alpha_bias2'] = df['alpha2'] - df['rtrue2']
    df['diff_bias'] = df['alpha_bias1'] - df['alpha_bias2']
    df['rho'] = RHO
    df.to_csv(RES / f'sweep_alpha_bias_rho{RHO}_{only}_SUB4.csv', index=False)

    cols = ['z_cal_gap', 'kelley_cal_gap', 'sqrt_alpha_cal_gap', 'sqrt_oracle_cal_gap']
    agg = df.groupby(['scenario', 'pair', 'frac'])[cols + ['diff_bias', 'alpha_bias1', 'alpha_bias2']].mean().round(3)
    agg['sqrt_beats_z'] = agg['sqrt_alpha_cal_gap'] < agg['z_cal_gap']
    pd.set_option('display.width', 200)
    print(agg.to_string())

    print('\nCrossover: smallest swept frac at which sqrt_alpha gap >= raw z gap')
    for (sc, pr), sub in agg.groupby(level=[0, 1]):
        bad = sub[~sub['sqrt_beats_z']]
        if len(bad):
            f0 = bad.index.get_level_values('frac').min()
            row = sub.xs(f0, level='frac').iloc[0]
            print(f'{sc:>18} {pr:>10}: frac = {f0:.1f} (differential alpha bias = {row["diff_bias"]:+.3f})')
        else:
            print(f'{sc:>18} {pr:>10}: sqrt_alpha beats raw z at every swept frac')
