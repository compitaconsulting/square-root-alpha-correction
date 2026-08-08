"""
Formal significance test for the sqrt-alpha fairness correction, parallel in
structure to the GLS-vs-UC significance test used in the combining study
(condition-level means, paired t-test across the 90 experimental conditions,
win-count tally).

Metric: log_abs_ratio = log(|slope_g_1 / slope_g_2|) for each of the four
scoring methods (pomp, z, kelley, sqrt_alpha). A perfectly fair method has
slope_g_1 == slope_g_2 in expectation, so log_abs_ratio == 0. |log_abs_ratio|
is therefore the per-replication fairness-violation magnitude; lower is
better, regardless of which instrument happened to have the higher slope in
a given replication.

For each of the 90 (N, reliability_pair, rho) conditions, the mean
|log_abs_ratio| across that condition's 500 replications is computed for all
four methods. Paired t-tests (paired by condition) then compare sqrt_alpha
against each of the other three methods.
"""

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('comparison_grid_results.csv')

methods = ['pomp', 'z', 'kelley', 'sqrt_alpha']
for m in methods:
    df[f'{m}_abs_log_ratio'] = df[f'{m}_log_abs_ratio'].abs()

cond_cols = ['N', 'omega1', 'omega2', 'rho']
agg = df.groupby(cond_cols)[[f'{m}_abs_log_ratio' for m in methods]].mean().reset_index()
print(f'Condition-level table: {len(agg)} conditions (expect 90)')

print()
print('=== Mean |log ratio| by method, across all 90 conditions ===')
for m in methods:
    print(f'{m:>12}: mean = {agg[f"{m}_abs_log_ratio"].mean():.4f}, median = {agg[f"{m}_abs_log_ratio"].median():.4f}')

print()
print('=== Paired t-tests: sqrt_alpha vs each alternative (df=89) ===')
results_summary = []
for m in ['pomp', 'z', 'kelley']:
    a = agg['sqrt_alpha_abs_log_ratio'].values
    b = agg[f'{m}_abs_log_ratio'].values
    diff = a - b  # negative diff = sqrt_alpha has LOWER (better) fairness violation
    t, p = stats.ttest_rel(a, b)
    wins = int((a < b).sum())  # conditions where sqrt_alpha strictly better
    ties = int((a == b).sum())
    mean_diff = diff.mean()
    print(f'sqrt_alpha vs {m:>8}: mean diff = {mean_diff:+.4f}, t(89) = {t:.2f}, p = {p:.3g}, '
          f'sqrt_alpha wins {wins}/90 conditions (ties: {ties})')
    results_summary.append(dict(comparison=f'sqrt_alpha_vs_{m}', mean_diff=mean_diff, t=t, df=89, p=p, wins=wins, ties=ties))

print()
print('=== Breakdown by reliability-gap category ===')
agg['gap'] = (agg['omega1'] - agg['omega2']).abs().round(3)
gap_map = {0.0: 'symmetric', 0.15: 'small_gap_1', 0.15000000000000013: 'small_gap_1'}
def classify_gap(row):
    g = abs(row['omega1'] - row['omega2'])
    if g < 0.001:
        return 'symmetric (gap=0)'
    elif g < 0.20:
        return 'small_gap (~0.15)'
    else:
        return 'large_gap (0.30)'
agg['gap_cat'] = agg.apply(classify_gap, axis=1)

for cat in ['symmetric (gap=0)', 'small_gap (~0.15)', 'large_gap (0.30)']:
    sub = agg[agg['gap_cat'] == cat]
    print(f'\n{cat}: n_conditions={len(sub)}')
    for m in methods:
        print(f'  {m:>12}: mean |log ratio| = {sub[f"{m}_abs_log_ratio"].mean():.4f}')

print()
print('=== Effect size (Cohen d for paired differences) ===')
for m in ['pomp', 'z', 'kelley']:
    a = agg['sqrt_alpha_abs_log_ratio'].values
    b = agg[f'{m}_abs_log_ratio'].values
    diff = a - b
    d = diff.mean() / diff.std(ddof=1)
    print(f'sqrt_alpha vs {m:>8}: Cohen d (paired) = {d:.3f}')

pd.DataFrame(results_summary).to_csv('comparison_significance_results.csv', index=False)
agg.to_csv('comparison_condition_level_means.csv', index=False)
print()
print('Wrote comparison_significance_results.csv and comparison_condition_level_means.csv')
