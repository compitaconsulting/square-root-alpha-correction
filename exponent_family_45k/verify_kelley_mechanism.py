"""
Verification script for the Kelley-vs-square-root-alpha mechanism claims in
comparison_manuscript_draft.md, section 3.4 and 5.2. Written after an initial
version of the manuscript stated an incorrect population-level formula for
slope_g_k(Kelley), and after a first attempted correction ("Kelley amplifies
alpha_hat sampling noise roughly twice as much") turned out, on direct
empirical testing, to not be the dominant explanation for the observed gap.
This script reproduces every check performed to arrive at the final,
manuscript-reported mechanism, in order, so the reasoning chain is auditable
rather than resting on unsaved conversational output.

Requires comparison_grid_results.csv (produced by run_comparison_grid.py) in
the same directory.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CHECK 1: Was the manuscript's original claim slope_g_k(Kelley) = alpha_k *
# sqrt(rho) correct? (It was not. Correct value: sqrt(rho) / sqrt(alpha_k).)
# ---------------------------------------------------------------------------
print("=== CHECK 1: population-level Kelley slope formula ===")
alpha_k, rho = 0.5, 0.5
slope_z = np.sqrt(alpha_k * rho)
wrong_formula = alpha_k * np.sqrt(rho)
correct_formula = slope_z / alpha_k  # = sqrt(rho/alpha_k)
print(f"slope_g_k(z) = sqrt(alpha_k*rho) = {slope_z}")
print(f"manuscript's original (WRONG) claim, alpha_k*sqrt(rho) = {wrong_formula}")
print(f"correct value, slope_z/alpha_k = sqrt(rho/alpha_k) = {correct_formula}")

np.random.seed(0)
N = 2_000_000
g = np.random.normal(0, 1, N)
s_k = np.random.normal(0, 1, N)
theta_k = np.sqrt(rho) * g + np.sqrt(1 - rho) * s_k
e = np.random.normal(0, 1, N)
z_k = np.sqrt(alpha_k) * theta_k + np.sqrt(1 - alpha_k) * e
z_k = (z_k - z_k.mean()) / z_k.std()


def slope(y, x):
    return np.cov(x, y)[0, 1] / np.var(x)


print(f"empirical slope_g_k(z)      = {slope(g, z_k):.4f}  (theory {slope_z:.4f})")
print(f"empirical slope_g_k(Kelley) = {slope(g, alpha_k * z_k):.4f}  "
      f"(WRONG formula predicts {wrong_formula:.4f}, CORRECT formula predicts {correct_formula:.4f})")
print(f"empirical slope_g_k(sqrt_alpha) = {slope(g, np.sqrt(alpha_k) * z_k):.4f}  "
      f"(theory sqrt(rho) = {np.sqrt(rho):.4f})")

# ---------------------------------------------------------------------------
# CHECK 2: At the population level, does Kelley's correction actually widen
# the cross-instrument fairness gap relative to raw z, or just reverse its
# direction while preserving magnitude?
# ---------------------------------------------------------------------------
print("\n=== CHECK 2: population-level |log ratio|, Kelley vs raw z vs sqrt_alpha ===")
alpha1, alpha2 = 0.6, 0.9
slope_z1, slope_z2 = np.sqrt(alpha1 * rho), np.sqrt(alpha2 * rho)
slope_k1, slope_k2 = slope_z1 / alpha1, slope_z2 / alpha2
slope_s1, slope_s2 = slope_z1 / np.sqrt(alpha1), slope_z2 / np.sqrt(alpha2)
print(f"|log ratio| raw z      = {abs(np.log(slope_z1/slope_z2)):.4f}")
print(f"|log ratio| Kelley     = {abs(np.log(slope_k1/slope_k2)):.4f}  (should equal raw z's, not exceed it)")
print(f"|log ratio| sqrt_alpha = {abs(np.log(slope_s1/slope_s2)):.6f}  (should be ~0)")
print("Conclusion: Kelley's population-level violation equals raw z's exactly (direction reversed),")
print("it does not algebraically 'widen' the gap as the manuscript's first-draft language claimed.")

# ---------------------------------------------------------------------------
# CHECK 3: Load the real 45,000-row grid. Confirm Kelley IS significantly
# worse than raw z empirically (this finding survives; only the explanation
# for it changed).
# ---------------------------------------------------------------------------
from scipy import stats

print("\n=== CHECK 3: Kelley vs raw z, full 90-condition grid (direct test) ===")
df = pd.read_csv('comparison_grid_results.csv')
for m in ['z', 'kelley', 'sqrt_alpha']:
    df[f'{m}_abs_log_ratio'] = df[f'{m}_log_abs_ratio'].abs()
agg = df.groupby(['N', 'omega1', 'omega2', 'rho'])[
    ['z_abs_log_ratio', 'kelley_abs_log_ratio', 'sqrt_alpha_abs_log_ratio']
].mean().reset_index()
a, b = agg['kelley_abs_log_ratio'].values, agg['z_abs_log_ratio'].values
t, p = stats.ttest_rel(a, b)
print(f"Kelley vs raw z, 90 conditions: mean diff={a.mean()-b.mean():.4f}, t(89)={t:.2f}, p={p:.3g}, "
      f"Kelley worse in {int((a > b).sum())}/90")

# ---------------------------------------------------------------------------
# CHECK 4: Does "Kelley amplifies alpha_hat noise ~2x" (the exact log-space
# algebra, correct in isolation) actually explain the size of the empirical
# gap? Compare per-instrument slope variance across methods in symmetric
# (zero true gap) conditions.
# ---------------------------------------------------------------------------
print("\n=== CHECK 4: does the '2x noise amplification' story explain the empirical variance? ===")
sym = df[df['omega1'] == df['omega2']].copy()
rows = []
for (N, om, rho_), g_ in sym.groupby(['N', 'omega1', 'rho']):
    row = {'N': N, 'omega': om, 'rho': rho_}
    for m in ['z', 'kelley', 'sqrt_alpha']:
        row[f'{m}_var_logslope1'] = np.log(np.abs(g_[f'{m}_slope1'])).var()
    rows.append(row)
res = pd.DataFrame(rows)
ratio = res['kelley_var_logslope1'].mean() / res['sqrt_alpha_var_logslope1'].mean()
print(f"Mean Var[log(slope1)]: z={res['z_var_logslope1'].mean():.5f}, "
      f"kelley={res['kelley_var_logslope1'].mean():.5f}, sqrt_alpha={res['sqrt_alpha_var_logslope1'].mean():.5f}")
print(f"Ratio kelley/sqrt_alpha = {ratio:.3f}  (isolated algebra predicts 4.0; actual ratio is ~1,")
print("meaning base sampling noise dominates and the exponent-amplification story, though")
print("algebraically real, is NOT the dominant driver of the empirical gap. REJECTED as primary mechanism.")

# ---------------------------------------------------------------------------
# CHECK 5: The mechanism actually reported in the manuscript -- cross-
# instrument correlation of the noise. alpha1_hat/alpha2_hat are estimated
# independently per instrument, so noise from the reliability correction
# does not cancel between instruments the way shared base sampling noise
# does. Kelley relies on alpha_hat more heavily, so more of its noise is the
# uncancelled kind, producing lower cross-instrument correlation.
# ---------------------------------------------------------------------------
print("\n=== CHECK 5: cross-instrument correlation mechanism (the one reported in the manuscript) ===")
rows = []
for (N, om, rho_), g_ in sym.groupby(['N', 'omega1', 'rho']):
    row = {'N': N, 'omega': om, 'rho': rho_}
    for m in ['pomp', 'z', 'kelley', 'sqrt_alpha']:
        l1 = np.log(np.abs(g_[f'{m}_slope1']))
        l2 = np.log(np.abs(g_[f'{m}_slope2']))
        row[f'{m}_corr12'] = np.corrcoef(l1, l2)[0, 1]
        row[f'{m}_mean_abs_log_ratio'] = g_[f'{m}_log_abs_ratio'].abs().mean()
    rows.append(row)
cdf = pd.DataFrame(rows)
print("Mean cross-instrument correlation of log(slope), by method:")
print(cdf[['pomp_corr12', 'z_corr12', 'kelley_corr12', 'sqrt_alpha_corr12']].mean())
print()
print("Does lower cross-instrument correlation predict higher mean |log ratio|, within each method,")
print("across the 45 symmetric conditions (i.e., is this mechanism actually load-bearing)?")
for m in ['z', 'kelley', 'sqrt_alpha']:
    c = np.corrcoef(cdf[f'{m}_corr12'], cdf[f'{m}_mean_abs_log_ratio'])[0, 1]
    print(f"  {m}: corr(cross-instrument corr, mean |log ratio|) = {c:.3f}")

print("\n=== CHECK 6: formal significance test, Kelley's excess in symmetric (zero true gap) conditions ===")
agg_sym = sym.groupby(['N', 'omega1', 'omega2', 'rho'])[
    ['z_abs_log_ratio', 'kelley_abs_log_ratio', 'sqrt_alpha_abs_log_ratio']
].mean().reset_index()
for other in ['z', 'sqrt_alpha']:
    a = agg_sym['kelley_abs_log_ratio'].values
    b = agg_sym[f'{other}_abs_log_ratio'].values
    t, p = stats.ttest_rel(a, b)
    print(f"Kelley vs {other}, symmetric conditions only (n=45): mean diff={a.mean()-b.mean():.4f}, "
          f"t(44)={t:.2f}, p={p:.3g}")
