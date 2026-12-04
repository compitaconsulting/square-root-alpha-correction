"""
SUB4 prototype: a non-circular evaluation criterion.

The old criterion (slope of g on the score, equal across instruments) gives
both instruments the same relation to g by construction. This prototype
instead targets each instrument's own standardized TRUE SCORE, zT_k, where
T_k = E[observed total_k | latent theta_k] (computed exactly from the item
response probabilities, so no construct-level linearity is assumed).

Two properties of a score c_k, both stated in terms of zT_k:
  calibration slope      : slope of zT_k regressed on c_k      (ideal = 1)
  conditional slope      : slope of c_k regressed on zT_k      (ideal = 1)
Scores compared: z, Kelley (alpha*z), sqrt_alpha (sqrt(alpha)*z), and
disattenuated (z/sqrt(alpha)).

Reuses study1_data_generator.py unchanged (same seeds as earlier studies).
"""

import numpy as np
from scipy.stats import norm

from study1_data_generator import (
    generate_condition, _likert_cutpoints, LIKERT_POINTS, P_ITEMS,
)
from comparison_metrics import cronbach_alpha, _z


def true_total_score(theta, a):
    """E[mean of items | theta] under the generator's item model."""
    cuts = _likert_cutpoints(LIKERT_POINTS)
    err_sd = np.sqrt(1 - a ** 2)
    p_ge = 1.0 - norm.cdf((cuts[None, :] - a * theta[:, None]) / err_sd)
    return 1.0 + p_ge.sum(axis=1)


def slope(y, x):
    return np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)


def one_rep(N, omega1, omega2, rho, rep):
    d = generate_condition(N, omega1, omega2, rho, replication=rep)
    out = {}
    for k, (theta, a, items, total) in enumerate(
            [(d['theta1'], d['a1'], d['items1'], d['total1']),
             (d['theta2'], d['a2'], d['items2'], d['total2'])], start=1):
        T = true_total_score(theta, a)
        zT = (T - T.mean()) / T.std(ddof=1)
        z = _z(total)
        al = max(cronbach_alpha(items), 0.01)
        scores = {'z': z, 'kelley': al * z, 'sqrt_alpha': np.sqrt(al) * z,
                  'disatten': z / np.sqrt(al)}
        for name, c in scores.items():
            out[f'{name}_cal{k}'] = slope(zT, c)      # zT on c
            out[f'{name}_cond{k}'] = slope(c, zT)     # c on zT
    return out


if __name__ == '__main__':
    import pandas as pd
    rows = []
    for (o1, o2) in [(0.75, 0.75), (0.60, 0.90)]:
        for rep in range(300):
            r = one_rep(1000, o1, o2, 0.50, rep)
            r['pair'] = f'{o1}/{o2}'
            rows.append(r)
    df = pd.DataFrame(rows)
    for pair, sub in df.groupby('pair'):
        print(f'\n=== omega pair {pair}: mean slopes over 300 reps (N=1000, rho=.5) ===')
        print(f'{"score":>11} | {"cal1":>6} {"cal2":>6} | {"cond1":>6} {"cond2":>6}')
        for name in ['z', 'kelley', 'sqrt_alpha', 'disatten']:
            print(f'{name:>11} | {sub[f"{name}_cal1"].mean():6.3f} {sub[f"{name}_cal2"].mean():6.3f} | '
                  f'{sub[f"{name}_cond1"].mean():6.3f} {sub[f"{name}_cond2"].mean():6.3f}')
