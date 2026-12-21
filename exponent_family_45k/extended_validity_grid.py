"""
Appendix simulation: instruments that differ in construct validity as well as
in reliability.

Generalizes the generating model in study1_data_generator.py so each
instrument's construct has its own relationship to the shared factor g:
    theta_k = sqrt(rho_k) * g + sqrt(1 - rho_k) * s_k,   k = 1, 2.
Setting rho_1 = rho_2 recovers the original model. Items, loadings, response
categories, and the four scoring methods are unchanged (they come from
study1_data_generator.py and comparison_metrics.py).

Design: four (rho_1, rho_2) pairs x six reliability pairs x three sample
sizes x 500 replications = 36,000 datasets. Seeds come from a base seed
different from the main grid's, so no dataset duplicates one in
comparison_grid_results.csv.

Writes extended_validity_results.csv (one row per replication) and
extended_validity_condition_means.csv (one row per condition), then prints
the summaries reported in the Appendix.
"""
import numpy as np
import pandas as pd

from study1_data_generator import (N_LEVELS, RELIABILITY_PAIRS, P_ITEMS, LIKERT_POINTS,
                                   N_REPLICATIONS, compute_loading, _likert_cutpoints, _discretize)
from comparison_metrics import cronbach_alpha, pomp_score, _z, _slope

EXT_BASE_SEED = 20261221
RHO_PAIRS = [(0.50, 0.50), (0.70, 0.50), (0.70, 0.30), (0.30, 0.70)]
METHODS = ['pomp', 'z', 'kelley', 'sqrt_alpha']


def generate(N, omega1, omega2, rho1, rho2, rng):
    g = rng.normal(0, 1, N)
    s1 = rng.normal(0, 1, N)
    s2 = rng.normal(0, 1, N)
    theta1 = np.sqrt(rho1) * g + np.sqrt(1 - rho1) * s1
    theta2 = np.sqrt(rho2) * g + np.sqrt(1 - rho2) * s2
    a1, a2 = compute_loading(omega1, P_ITEMS), compute_loading(omega2, P_ITEMS)
    x1 = a1 * theta1[:, None] + rng.normal(0, np.sqrt(1 - a1**2), (N, P_ITEMS))
    x2 = a2 * theta2[:, None] + rng.normal(0, np.sqrt(1 - a2**2), (N, P_ITEMS))
    cut = _likert_cutpoints(LIKERT_POINTS)
    return g, _discretize(x1, cut), _discretize(x2, cut)


def score(g, items1, items2):
    out = {}
    t1, t2 = items1.mean(axis=1), items2.mean(axis=1)
    a1, a2 = max(cronbach_alpha(items1), 0.01), max(cronbach_alpha(items2), 0.01)
    z1, z2 = _z(t1), _z(t2)
    scores = {'pomp': (pomp_score(t1), pomp_score(t2)), 'z': (z1, z2),
              'kelley': (a1 * z1, a2 * z2), 'sqrt_alpha': (np.sqrt(a1) * z1, np.sqrt(a2) * z2)}
    out['alpha1_hat'], out['alpha2_hat'] = a1, a2
    for m, (c1, c2) in scores.items():
        s1, s2 = _slope(g, c1), _slope(g, c2)
        ratio = s1 / s2 if (np.isfinite(s1) and np.isfinite(s2) and s2 != 0) else np.nan
        out[f'{m}_abs_log_ratio'] = abs(np.log(ratio)) if (np.isfinite(ratio) and ratio > 0) else np.nan
    return out


rows = []
for i_rho, (rho1, rho2) in enumerate(RHO_PAIRS):
    for i_pair, (omega1, omega2) in enumerate(RELIABILITY_PAIRS):
        for i_n, N in enumerate(N_LEVELS):
            for rep in range(N_REPLICATIONS):
                rng = np.random.default_rng(np.random.SeedSequence([EXT_BASE_SEED, i_rho, i_pair, i_n, rep]))
                r = dict(N=N, omega1=omega1, omega2=omega2, rho1=rho1, rho2=rho2, replication=rep)
                r.update(score(*generate(N, omega1, omega2, rho1, rho2, rng)))
                rows.append(r)
    print(f'rho pair {rho1:.2f}, {rho2:.2f} done', flush=True)

df = pd.DataFrame(rows)
df.to_csv('extended_validity_results.csv', index=False)
cols = [f'{m}_abs_log_ratio' for m in METHODS]
cond = df.groupby(['N', 'omega1', 'omega2', 'rho1', 'rho2'], as_index=False)[cols + ['alpha1_hat', 'alpha2_hat']].mean()
cond.to_csv('extended_validity_condition_means.csv', index=False)
print('Wrote', len(df), 'rows and', len(cond), 'condition means')

def show(label, sub):
    print(f'{label}: ' + ', '.join(f'{m} = {sub[c].mean():.4f}' for m, c in zip(METHODS, cols)))

print('\nA.1 Validation: rho_1 = rho_2 = .50 against the main grid subset at rho = .50')
base = cond[(cond.rho1 == 0.5) & (cond.rho2 == 0.5)]
show('  Extended grid', base)
try:
    main = pd.read_csv('comparison_condition_level_means.csv')
    show('  Main grid    ', main[main.rho == 0.5])
except FileNotFoundError:
    print('  (run comparison_significance_test.py first for the main-grid comparison)')
for om in (0.60, 0.75, 0.90):
    a = pd.concat([base.loc[base.omega1 == om, 'alpha1_hat'], base.loc[base.omega2 == om, 'alpha2_hat']])
    print(f'  Mean alpha at omega = {om:.2f}: {a.mean():.4f}')

eq_om, eq_rho = cond.omega1 == cond.omega2, cond.rho1 == cond.rho2
print('\nA.2 Regime 1: equal reliability, unequal validity')
for r1, r2 in [(0.30, 0.70), (0.70, 0.30)]:
    show(f'  rho = ({r1:.2f}, {r2:.2f})', cond[eq_om & (cond.rho1 == r1) & (cond.rho2 == r2)])
print('A.2 Regime 2: unequal reliability, equal validity')
for o1, o2 in [(0.60, 0.75), (0.60, 0.90), (0.75, 0.90)]:
    show(f'  omega = ({o1:.2f}, {o2:.2f})', cond[eq_rho & (cond.omega1 == o1) & (cond.omega2 == o2)])
# In every unequal-reliability pair, instrument 2 is the more reliable one.
aligned = cond[~eq_om & (cond.rho2 > cond.rho1)]
opposed = cond[~eq_om & (cond.rho2 < cond.rho1)]
print('A.2 Regime 3: both differ')
show('  Aligned (more reliable is more valid)', aligned)
show('  Opposed (more reliable is less valid)', opposed)
pooled = cond[~eq_om].groupby(['omega1', 'omega2', 'rho1', 'rho2'])[cols].mean()
winners = pooled.idxmin(axis=1).str.replace('_abs_log_ratio', '')
print('  Smallest mean |log ratio| across the 12 unequal-reliability conditions:', winners.value_counts().to_dict())
print('  Square-root-alpha wins:', [k for k, v in winners.items() if v == 'sqrt_alpha'])
rep = cond[(cond.omega1 == 0.60) & (cond.omega2 == 0.90) & (cond.rho1 == 0.70) & (cond.rho2 == 0.30)]
print('  omega (.60, .90), rho (.70, .30), square-root-alpha by N:',
      dict(zip(rep.N, rep.sqrt_alpha_abs_log_ratio.round(4))))
