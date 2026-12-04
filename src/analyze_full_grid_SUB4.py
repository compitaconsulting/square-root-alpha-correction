"""
SUB4 full-grid analysis.

Unit of analysis: each of the 240 design cells is a fixed design point, not a
random sample of conditions, so no t-test across cells is reported. Within
each cell the 500 replications are independent Monte Carlo draws; cell-level
differences carry a Monte Carlo standard error (sd / sqrt(500)) and a 95%
interval. Cells are classified as sqrt-alpha better, raw z better, or tied
(interval contains 0).

Also tests the decision rule from derivation_decision_rule_SUB4.md:
sqrt-alpha is more level than raw z iff |sqrt(r1/a1) - sqrt(r2/a2)| < |sqrt(r1) - sqrt(r2)|,
evaluated at each cell's mean alpha_hat and mean exact reliability.
"""

import glob
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / 'full_grid_SUB4_part_*.csv')))], ignore_index=True)
keys = ['scenario', 'omega1', 'omega2', 'N', 'rho']
print('rows:', len(df), '| cells:', df.groupby(keys).ngroups, '| reps per cell:', df.groupby(keys).size().unique())

df['d_gap'] = df['sqrt_alpha_cal_gap'] - df['z_cal_gap']          # negative = sqrt better
df['d_agree'] = df['sqrt_alpha_agree'] - df['z_agree']            # positive = sqrt better

agg = df.groupby(keys).agg(
    z_gap=('z_cal_gap', 'mean'), kelley_gap=('kelley_cal_gap', 'mean'),
    sqrt_gap=('sqrt_alpha_cal_gap', 'mean'), oracle_gap=('sqrt_oracle_cal_gap', 'mean'),
    d_gap=('d_gap', 'mean'), d_gap_se=('d_gap', lambda x: x.std(ddof=1) / np.sqrt(len(x))),
    d_agree=('d_agree', 'mean'), d_agree_se=('d_agree', lambda x: x.std(ddof=1) / np.sqrt(len(x))),
    flip=('sqrt_alpha_flip_vs_z', 'mean'),
    a1=('alpha1', 'mean'), a2=('alpha2', 'mean'), r1=('rtrue1', 'mean'), r2=('rtrue2', 'mean'),
).reset_index()

lo = agg['d_gap'] - 1.96 * agg['d_gap_se']
hi = agg['d_gap'] + 1.96 * agg['d_gap_se']
agg['observed'] = np.where(hi < 0, 'sqrt', np.where(lo > 0, 'z', 'tie'))
b1, b2 = np.sqrt(agg.r1 / agg.a1), np.sqrt(agg.r2 / agg.a2)
agg['pred_sq'] = (b1 - b2).abs()
agg['pred_z'] = (np.sqrt(agg.r1) - np.sqrt(agg.r2)).abs()
agg['rule_says'] = np.where(agg.pred_sq < agg.pred_z, 'sqrt', 'z')
agg['equal_r'] = (agg.omega1 == agg.omega2)
agg.to_csv(RES / 'full_grid_SUB4_cell_summary.csv', index=False)

pd.set_option('display.width', 220)
print('\n=== Observed winner on calibration gap, all 240 cells ===')
print(agg['observed'].value_counts().to_string())

print('\n=== By scenario: mean calibration gap and observed winner counts ===')
t = agg.groupby('scenario', sort=False).agg(
    z=('z_gap', 'mean'), kelley=('kelley_gap', 'mean'), sqrt_alpha=('sqrt_gap', 'mean'),
    oracle=('oracle_gap', 'mean'),
    sqrt_wins=('observed', lambda s: (s == 'sqrt').sum()), z_wins=('observed', lambda s: (s == 'z').sum()),
    ties=('observed', lambda s: (s == 'tie').sum())).round(3)
print(t.to_string())

print('\n=== Decision rule vs observed (cells with a decisive observed winner) ===')
dec = agg[agg.observed != 'tie']
print('decisive cells:', len(dec), '| rule correct:', int((dec.rule_says == dec.observed).sum()),
      f'({100 * (dec.rule_says == dec.observed).mean():.1f}%)')
wrong = dec[dec.rule_says != dec.observed]
if len(wrong):
    print('rule misses:')
    print(wrong[keys + ['pred_z', 'pred_sq', 'z_gap', 'sqrt_gap', 'observed', 'rule_says']].round(3).to_string(index=False))

print('\n=== Sample size: share of cells where sqrt-alpha is decisively better, by N ===')
print(agg.groupby('N')['observed'].apply(lambda s: (s == 'sqrt').mean()).round(3).to_string())

print('\n=== Sign agreement (sqrt-alpha minus raw z), cell-level ===')
print(f'mean difference = {agg.d_agree.mean():+.4f}; cells decisively better (sqrt): '
      f'{int((agg.d_agree - 1.96 * agg.d_agree_se > 0).sum())}; decisively worse: '
      f'{int((agg.d_agree + 1.96 * agg.d_agree_se < 0).sum())}; of {len(agg)}')

print('\n=== People reclassified vs raw z (sqrt-alpha), by reliability pair, mean over cells ===')
print(agg.groupby(['omega1', 'omega2'])['flip'].mean().round(4).to_string())
