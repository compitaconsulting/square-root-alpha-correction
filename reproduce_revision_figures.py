"""
reproduce_revision_figures.py

Reproduces every statistic in the current draft of "A Fair Comparison" that
is not already produced by comparison_significance_test.py or
verify_kelley_mechanism.py. Those two scripts cover the section 4.2 headline
comparison and the mechanism-diagnostic checks behind sections 3.4 and 5.2;
this script covers everything added during the most recent revision pass:
the bitwise-identity check (section 4.1), the forward/reverse-direction
fairness table (sections 3.5 and 6), the exponent-sweep Table 1 (section
4.3), the in-band/out-of-band robustness check (section 4.4), the
not-a-number replication count (section 3.5), and the log-versus-raw
cross-instrument slope correlations (section 4.3).

Requires comparison_grid_results.csv (produced by run_comparison_grid.py)
and comparison_condition_level_means.csv (produced by
comparison_significance_test.py) in the same directory. Run
run_comparison_grid.py and comparison_significance_test.py first if those
files are not already present.
"""

import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv('comparison_grid_results.csv')
agg = pd.read_csv('comparison_condition_level_means.csv')

METHODS = ['pomp', 'z', 'kelley', 'sqrt_alpha']
COND_COLS = ['N', 'omega1', 'omega2', 'rho']

print(f'Loaded comparison_grid_results.csv: {len(df)} rows')
print(f'Loaded comparison_condition_level_means.csv: {len(agg)} conditions')

# =============================================================================
# SECTION 4.1 -- bitwise identity of corr(c_k, g) across all four methods
# =============================================================================
print('\n' + '=' * 70)
print('SECTION 4.1: correlation invariance across methods (exact, not 2.8e-15)')
print('=' * 70)
maxdiff = 0.0
for inst in ['corr1', 'corr2']:
    base = df[f'z_{inst}']
    for m in METHODS:
        d = (df[f'{m}_{inst}'] - base).abs().max()
        maxdiff = max(maxdiff, d)
exact = all(
    np.array_equal(df[f'{m}_{inst}'].values, df[f'z_{inst}'].values)
    for m in METHODS for inst in ['corr1', 'corr2']
)
print(f'Maximum absolute difference across all methods and both instruments: {maxdiff}')
print(f'Bitwise identical across all 45,000 replications: {exact}')

# =============================================================================
# SECTION 3.5 -- the 27 not-a-number replications
# =============================================================================
print('\n' + '=' * 70)
print('SECTION 3.5: dropped (not-a-number) replications')
print('=' * 70)
for m in METHODS:
    nan_rows = df[df[f'{m}_log_abs_ratio'].isna()]
    n_nan = len(nan_rows)
    if n_nan:
        opp_sign = ((nan_rows[f'{m}_slope1'] * nan_rows[f'{m}_slope2']) < 0).all()
        print(f'{m}: {n_nan} NaN, all at N={sorted(nan_rows.N.unique())}, '
              f'rho={sorted(nan_rows.rho.unique())}, opposite-signed slopes: {opp_sign}')

# =============================================================================
# SECTION 4.3 -- log-absolute-slope vs raw-slope cross-instrument correlation
# (symmetric-reliability conditions, condition-level mean of the correlation)
# =============================================================================
print('\n' + '=' * 70)
print('SECTION 4.3: cross-instrument correlation, log|slope| vs raw slope')
print('(symmetric-reliability conditions only, matching the .41/.54/.50 figures)')
print('=' * 70)
sym = df[df['omega1'] == df['omega2']].copy()
rows_log, rows_raw = [], []
for (N, om, rho_), g_ in sym.groupby(['N', 'omega1', 'rho']):
    row_log, row_raw = {}, {}
    for m in METHODS:
        l1, l2 = np.log(np.abs(g_[f'{m}_slope1'])), np.log(np.abs(g_[f'{m}_slope2']))
        row_log[m] = np.corrcoef(l1, l2)[0, 1]
        row_raw[m] = np.corrcoef(g_[f'{m}_slope1'], g_[f'{m}_slope2'])[0, 1]
    rows_log.append(row_log)
    rows_raw.append(row_raw)
cdf_log, cdf_raw = pd.DataFrame(rows_log), pd.DataFrame(rows_raw)
print('LOG-based mean cross-instrument correlation (as reported in the manuscript):')
print(cdf_log[METHODS].mean().round(3))
print('\nRAW-slope mean cross-instrument correlation (what a replicator gets using raw slopes):')
print(cdf_raw[METHODS].mean().round(3))

# =============================================================================
# SECTION 4.3 / 3.4 -- Table 1: exponent sweep e = 0 (raw z) to e = 1 (Kelley)
# =============================================================================
print('\n' + '=' * 70)
print('SECTION 4.3 / Table 1: exponent-family sweep')
print('=' * 70)
D = np.log(df['alpha2_hat']) - np.log(df['alpha1_hat'])
lr_z = df['z_log_abs_ratio']

def condlevel_mean_abs(e):
    vals = (lr_z + e * D).abs()
    tmp = pd.DataFrame({**{k: df[k] for k in COND_COLS}, 'v': vals})
    return tmp.groupby(COND_COLS)['v'].mean().mean()

print(f'{"e":>6} | {"mean |log ratio|":>18}')
for e in [0, 0.30, 0.39, 0.45, 0.50, 0.70, 1.0]:
    print(f'{e:>6.2f} | {condlevel_mean_abs(e):>18.4f}')

es = np.linspace(0, 1, 201)
means = [condlevel_mean_abs(e) for e in es]
best = int(np.argmin(means))
print(f'\nEmpirical minimum: e = {es[best]:.3f}, mean |log ratio| = {means[best]:.4f}')

# identity check: sqrt_alpha and kelley log ratios equal lr_z + e*D exactly
diff_sqrt = (df['sqrt_alpha_log_abs_ratio'] - (lr_z + 0.5 * D)).abs().max()
diff_kelley = (df['kelley_log_abs_ratio'] - (lr_z + 1.0 * D)).abs().max()
print(f'\nIdentity check, sqrt_alpha vs (log_ratio_z + 0.5*D): max abs diff = {diff_sqrt:.2e}')
print(f'Identity check, kelley vs (log_ratio_z + 1.0*D): max abs diff = {diff_kelley:.2e}')

# variance-minimizing e-star, pooled and within-condition
df['_D'] = D
cov_pooled = np.cov(lr_z.dropna(), D[lr_z.notna()])[0, 1]
var_D_pooled = D.var()
def within_cond_cov(data, s1, s2):
    out = []
    for _, g_ in data.groupby(COND_COLS):
        a = g_[s1].dropna()
        b = g_[s2].loc[a.index]
        if len(a) > 2:
            out.append(np.cov(a, b)[0, 1])
    return np.mean(out)
cov_wc = within_cond_cov(df, 'z_log_abs_ratio', '_D')
var_D_wc = df.groupby(COND_COLS)['_D'].var().mean()
print(f'\ne-star (variance-minimizing), pooled = {-cov_pooled/var_D_pooled:.4f}, '
      f'within-condition = {-cov_wc/var_D_wc:.4f}')

# =============================================================================
# SECTION 6 (LIMITATIONS) -- forward vs reverse regression direction
# =============================================================================
print('\n' + '=' * 70)
print('SECTION 6: forward vs reverse-direction fairness violation')
print('=' * 70)
for m in ['z', 'kelley', 'sqrt_alpha']:
    fwd1, fwd2 = df[f'{m}_slope1'], df[f'{m}_slope2']
    c1, c2 = df[f'{m}_corr1'], df[f'{m}_corr2']
    rev1, rev2 = c1 ** 2 / fwd1, c2 ** 2 / fwd2
    ratio = rev1 / rev2
    log_ratio_rev = np.where(ratio > 0, np.log(np.abs(ratio)), np.nan)
    tmp = pd.DataFrame({**{k: df[k] for k in COND_COLS}, 'v': np.abs(log_ratio_rev)})
    rev_mean = tmp.groupby(COND_COLS)['v'].mean().mean()
    fwd_mean = condlevel_mean_abs(0 if m == 'z' else (1.0 if m == 'kelley' else 0.5))
    print(f'{m:>12}: forward = {fwd_mean:.4f}, reverse = {rev_mean:.4f}')

wide = df[(df['omega1'] == 0.6) & (df['omega2'] == 0.9)]
print('\nWidest reliability gap (omega = .6/.9), forward vs reverse:')
for m in ['z', 'sqrt_alpha', 'kelley']:
    fwd = wide[f'{m}_log_abs_ratio'].abs().mean()
    c1, c2 = wide['z_corr1'], wide['z_corr2']
    f1, f2 = wide[f'{m}_slope1'], wide[f'{m}_slope2']
    r1, r2 = c1 ** 2 / f1, c2 ** 2 / f2
    ratio = r1 / r2
    rev = np.log(np.abs(ratio[ratio > 0])).abs().mean()
    print(f'{m:>12}: forward = {fwd:.4f}, reverse = {rev:.4f}')

# =============================================================================
# SECTION 4.4 -- in-band (.30-.70) vs out-of-band (.10, .90) robustness check
# =============================================================================
print('\n' + '=' * 70)
print('SECTION 4.4: in-band vs out-of-band robustness check (4th check)')
print('=' * 70)

def report(subset, label):
    n = len(subset)
    diff = subset['sqrt_alpha_abs_log_ratio'].values - subset['z_abs_log_ratio'].values
    d = diff.mean() / diff.std(ddof=1)
    wins = int((subset['sqrt_alpha_abs_log_ratio'] < subset['z_abs_log_ratio']).sum())
    t, p = stats.ttest_rel(subset['sqrt_alpha_abs_log_ratio'], subset['z_abs_log_ratio'])
    print(f'{label:>28}: n={n:>3}, sqrt={subset.sqrt_alpha_abs_log_ratio.mean():.4f}, '
          f'z={subset.z_abs_log_ratio.mean():.4f}, kelley={subset.kelley_abs_log_ratio.mean():.4f}, '
          f'd={d:.2f}, wins={wins}/{n}, t={t:.2f}, p={p:.3g}')

report(agg, 'Full grid (90 conditions)')
report(agg[(agg['rho'] >= 0.30) & (agg['rho'] <= 0.70)], 'In-band (.30-.70, n=54)')
report(agg[(agg['rho'] == 0.10) | (agg['rho'] == 0.90)], 'Out-of-band (.10/.90, n=36)')

print('\nDone. Every number above corresponds to a figure in the current draft; see the')
print('README for the section-by-section map from script to manuscript claim.')
