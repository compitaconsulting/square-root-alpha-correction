"""
Comparison-accuracy metrics module (new direction, post-manuscript pivot).

Reframes the question from "how best to COMBINE two instruments into one
composite" to "how best to place two DIFFERENT instruments' scores on a
common, fair metric for direct COMPARISON, without collapsing them into one
number." Reuses study1_data_generator.py's bifactor generating model
unchanged (same seeds, same 90-condition design) so results are directly
comparable to the earlier combining study, but scores and evaluates each
instrument SEPARATELY rather than producing a composite.

Three per-instrument standardization/scoring methods are tested:
  1. POMP-style rescale: (total_k - 1) / (max-1) * 100, fixed theoretical
     range, matching the framework's existing POMP baseline definition.
  2. Sample z-score: (total_k - mean) / sd, standardized within-sample.
  3. Kelley-regressed ("true score") estimate: alpha_hat_k * z_k, the
     classical minimum-mean-squared-error estimator of an examinee's true
     score from a fallible observed score (Kelley, 1923, as reproduced in
     Nunnally & Bernstein, 1994), which shrinks a less reliable instrument's
     scores toward the mean in proportion to its own reliability.

Fairness/accuracy logic:
Under the generating model, theta_k = sqrt(rho)*g + sqrt(1-rho)*s_k, so BOTH
instruments carry the identical TRUE relationship to the shared factor g
(corr(theta_k, g) = sqrt(rho) exactly, for k = 1 and 2, regardless of
omega1/omega2). Only reliability (omega1 vs omega2) differs between
instruments in the asymmetric conditions. This isolates a clean question:
does a given standardization method make a fixed difference in the
transformed score correspond to the SAME expected difference in true g,
regardless of which instrument produced it? The slope of g regressed on the
transformed score (slope_g = cov(g, c_k) / var(c_k)) answers that directly;
a "fair" method should show slope_g_1 approximately equal to slope_g_2 even
when omega1 != omega2. A method for which the slopes diverge as the
reliability gap widens is not a level playing field: an identical score gap
on the two instruments implies different true-g gaps depending on which
instrument produced it.
"""

import numpy as np

from study1_data_generator import (
    generate_condition, N_LEVELS, RELIABILITY_PAIRS, RHO_LEVELS, N_REPLICATIONS,
)


def cronbach_alpha(items):
    item_var = items.var(axis=0, ddof=1)
    total_var = items.sum(axis=1).var(ddof=1)
    p = items.shape[1]
    if total_var <= 0:
        return 0.0
    alpha = (p / (p - 1)) * (1 - item_var.sum() / total_var)
    return alpha


def _z(x):
    sd = x.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return np.full_like(x, np.nan, dtype=float)
    return (x - x.mean()) / sd


def pomp_score(total, scale_min=1, scale_max=7):
    return (total - scale_min) / (scale_max - scale_min) * 100.0


def kelley_score(total, items):
    alpha_hat = cronbach_alpha(items)
    alpha_hat = max(alpha_hat, 0.01)
    z = _z(total)
    return alpha_hat * z, alpha_hat


def sqrt_alpha_score(total, items):
    """Scale the z-score by sqrt(reliability) rather than reliability itself.
    This is NOT the classical Kelley true-score estimator (which shrinks a
    score toward the mean to best predict that SAME instrument's own true
    score). It is the correction that keeps a fallible predictor's slope on
    an external criterion invariant to the predictor's own reliability
    (the disattenuation-for-predictor-unreliability identity from classical
    validity theory), which is the property a FAIR cross-instrument
    comparison scale needs: a given point difference on this scale implies
    the same expected difference in the shared construct g regardless of
    which instrument produced it."""
    alpha_hat = cronbach_alpha(items)
    alpha_hat = max(alpha_hat, 0.01)
    z = _z(total)
    return np.sqrt(alpha_hat) * z, alpha_hat


def _slope(y, x):
    """OLS slope of y on x: cov(x,y)/var(x)."""
    vx = np.var(x, ddof=1)
    if vx == 0 or not np.isfinite(vx):
        return np.nan
    cxy = np.cov(x, y, ddof=1)[0, 1]
    return cxy / vx


def score_replication(N, omega1, omega2, rho, replication):
    d = generate_condition(N, omega1, omega2, rho, replication=replication)
    g, total1, total2 = d['g'], d['total1'], d['total2']
    items1, items2 = d['items1'], d['items2']

    pomp1, pomp2 = pomp_score(total1), pomp_score(total2)
    z1, z2 = _z(total1), _z(total2)
    kelley1, alpha1_hat = kelley_score(total1, items1)
    kelley2, alpha2_hat = kelley_score(total2, items2)
    sqrta1, _ = sqrt_alpha_score(total1, items1)
    sqrta2, _ = sqrt_alpha_score(total2, items2)

    row = dict(N=N, omega1=omega1, omega2=omega2, rho=rho, replication=replication,
               alpha1_hat=alpha1_hat, alpha2_hat=alpha2_hat)

    methods = {'pomp': (pomp1, pomp2), 'z': (z1, z2), 'kelley': (kelley1, kelley2),
               'sqrt_alpha': (sqrta1, sqrta2)}
    for name, (c1, c2) in methods.items():
        corr1 = np.corrcoef(c1, g)[0, 1] if np.all(np.isfinite(c1)) else np.nan
        corr2 = np.corrcoef(c2, g)[0, 1] if np.all(np.isfinite(c2)) else np.nan
        slope1 = _slope(g, c1)
        slope2 = _slope(g, c2)
        if np.isfinite(slope1) and np.isfinite(slope2) and slope2 != 0:
            ratio = slope1 / slope2
        else:
            ratio = np.nan
        row[f'{name}_corr1'] = corr1
        row[f'{name}_corr2'] = corr2
        row[f'{name}_slope1'] = slope1
        row[f'{name}_slope2'] = slope2
        row[f'{name}_slope_ratio'] = ratio
        row[f'{name}_log_abs_ratio'] = np.log(abs(ratio)) if (np.isfinite(ratio) and ratio > 0) else np.nan

    return row


if __name__ == '__main__':
    print('=== Self-test: comparison metrics, corner conditions ===')
    print(f'{"N":>5} {"omega1":>7} {"omega2":>7} {"rho":>5} | {"pomp ratio":>10} | {"z ratio":>8} | {"kelley ratio":>12} | {"sqrt_alpha ratio":>16}')
    for N in [100, 1000]:
        for pair in [(0.90, 0.90), (0.60, 0.90)]:
            for rho in [0.10, 0.50, 0.90]:
                omega1, omega2 = pair
                row = score_replication(N, omega1, omega2, rho, replication=0)
                print(f"{N:>5} {omega1:>7.2f} {omega2:>7.2f} {rho:>5.2f} | "
                      f"{row['pomp_slope_ratio']:>10.3f} | {row['z_slope_ratio']:>8.3f} | {row['kelley_slope_ratio']:>12.3f} | {row['sqrt_alpha_slope_ratio']:>16.3f}")
