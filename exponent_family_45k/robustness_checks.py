"""
Reproduces the first three robustness checks in Section 4.4: a Wilcoxon
signed-rank test on the 90 condition-level means, the grid without the
18 conditions at rho = .10, and the grid restricted to N = 100. The fourth
check (in-band conditions) is in reproduce_revision_figures.py.
Run after comparison_significance_test.py, which writes the condition-level means.
"""
import pandas as pd
from scipy import stats

agg = pd.read_csv('comparison_condition_level_means.csv')
others = ['pomp', 'z', 'kelley']

def col(m):
    return f'{m}_abs_log_ratio'

print('Check 1: Wilcoxon signed-rank test, all 90 conditions')
for m in others:
    w, p = stats.wilcoxon(agg[col('sqrt_alpha')], agg[col(m)])
    print(f'  square-root-alpha vs {m:>6}: W = {w:.1f}, p = {p:.3g}')

for label, sub in [('Check 2: rho = .10 conditions removed', agg[agg['rho'] != 0.10]),
                   ('Check 3: N = 100 only', agg[agg['N'] == 100])]:
    print(label, f'(n = {len(sub)})')
    for m in others:
        t, p = stats.ttest_rel(sub[col('sqrt_alpha')], sub[col(m)])
        lower = int((sub[col('sqrt_alpha')] < sub[col(m)]).sum())
        print(f'  square-root-alpha vs {m:>6}: t({len(sub)-1}) = {t:.2f}, p = {p:.3g}, lower in {lower} of {len(sub)}')
