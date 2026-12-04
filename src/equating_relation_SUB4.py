"""
SUB4 equating-relation check.

Claim to verify (derived by hand, from memory of the equating literature, NOT
yet checked against Levine 1955, Hanson 1991, or Kolen & Brennan):
  A true-score linear linking of instrument X to instrument Y, which maps
  y* = mu_Y + (sd_TY / sd_TX) * (x - mu_X), is the same comparison as setting
  the disattenuated scores equal: z_X / sqrt(r_X) = z_Y / sqrt(r_Y).
  The disattenuated score (exponent -1/2) is conditionally unbiased for the
  standardized true score, so it satisfies a first-order-equity-type property.
  The sqrt-alpha score (exponent +1/2) is calibrated instead (Kelley
  regression in true-score SD units). The two are different members of one
  exponent family, and neither dominates on every criterion.

Checks:
  1. Algebraic identity: Levine-type true-score mapping vs disattenuated
     comparison (should agree to floating-point precision).
  2. Properties of z, kelley, sqrt_alpha, disattenuated: calibration gap and
     conditional-unbiasedness gap between instruments, and agreement of the
     "who is higher" call with the true standing difference.
Uses the exact true score from generator_SUB4.py and the exact reliability
r = var(T)/var(X) of each instrument's sum score.
"""

import numpy as np
import pandas as pd

from generator_SUB4 import generate

N = 1000
N_REPS = 200


def zs(x):
    return (x - x.mean()) / x.std(ddof=1)


def slope(y, x):
    return np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)


def one_rep(rho, o1, o2, rep, tag):
    spec1 = dict(omega=o1, p=8, points=7)
    spec2 = dict(omega=o2, p=8, points=7)
    d = generate(N, rho, spec1, spec2, rep, tag)
    X, Y = d['total1'], d['total2']
    TX, TY = d['T1'], d['T2']
    zX, zY, zTX, zTY = zs(X), zs(Y), zs(TX), zs(TY)
    rX, rY = TX.var(ddof=1) / X.var(ddof=1), TY.var(ddof=1) / Y.var(ddof=1)

    # 1. identity check: Levine-type true-score mapping of X onto Y's z metric
    y_star_z = (TY.std(ddof=1) / TX.std(ddof=1)) * (X.std(ddof=1) / Y.std(ddof=1)) * zX
    lhs = zY - y_star_z                                   # mapped X vs observed Y
    rhs = -np.sqrt(rY) * (zX / np.sqrt(rX) - zY / np.sqrt(rY))   # disattenuated difference, rescaled
    ident = np.max(np.abs(lhs - rhs))

    scores = {
        'z': (zX, zY),
        'kelley': (rX * zX, rY * zY),                     # exact-r version, observed-SD units
        'sqrt_r': (np.sqrt(rX) * zX, np.sqrt(rY) * zY),   # calibrated (sqrt-alpha with exact r)
        'disatten': (zX / np.sqrt(rX), zY / np.sqrt(rY)),  # Levine-type true-score link
    }
    row = dict(rho=rho, omega1=o1, omega2=o2, rep=rep, ident=ident)
    true_diff = zTX - zTY
    for m, (c1, c2) in scores.items():
        row[f'{m}_cal_gap'] = abs(slope(zTX, c1) - slope(zTY, c2))
        row[f'{m}_cond_gap'] = abs(slope(c1, zTX) - slope(c2, zTY))
        diff = c1 - c2
        row[f'{m}_agree'] = np.mean(np.sign(diff) == np.sign(true_diff))
        row[f'{m}_corr_diff'] = np.corrcoef(diff, true_diff)[0, 1]
    row['call_differs_sqrt_vs_disatten'] = np.mean(
        np.sign(scores['sqrt_r'][0] - scores['sqrt_r'][1]) != np.sign(scores['disatten'][0] - scores['disatten'][1]))
    return row


if __name__ == '__main__':
    rows, tag = [], 9000
    for rho in (1.0, 0.5):
        for (o1, o2) in ((0.60, 0.90), (0.75, 0.85)):
            for rep in range(N_REPS):
                rows.append(one_rep(rho, o1, o2, rep, tag))
            tag += 1
    df = pd.DataFrame(rows)
    print(f'Check 1: max |Levine-type mapping - disattenuated difference| over all reps = {df.ident.max():.2e}')
    ms = ['z', 'kelley', 'sqrt_r', 'disatten']
    g = df.groupby(['rho', 'omega1', 'omega2'])
    for label, suffix in (('Calibration gap |slope(zT on c)_1 - _2| (0 = calibrated alike)', 'cal_gap'),
                          ('Conditional-unbiasedness gap |slope(c on zT)_1 - _2| (0 = equity-type property)', 'cond_gap'),
                          ('Agreement of "who is higher" with true standing', 'agree'),
                          ('Correlation of score difference with true standing difference', 'corr_diff')):
        print(f'\n{label}')
        print(g[[f'{m}_{suffix}' for m in ms]].mean().round(3).to_string())
    print('\nShare of people whose "higher" call differs between sqrt_r and disattenuated')
    print(g['call_differs_sqrt_vs_disatten'].mean().round(4).to_string())
