"""
SUB4 practical illustration.

Real data: Holzinger & Swineford (1939) ability tests, N = 301 seventh and
eighth graders from two schools (Pasteur, Grant-White), as distributed with
the semopy Python package (holzinger_swineford39_data.csv). Nine tests form
three scales of three tests each: visual (x1-x3), textual (x4-x6), speed
(x7-x9). The scales differ in reliability (alpha .63, .89, .69), which is the
situation the correction addresses.

No ground truth exists for real data, so this illustration shows what the
choice of score CHANGES, not which choice is correct. Scale scores are the
mean of the within-sample z-scored tests. Compared scores: raw z, Kelley
(alpha*z), sqrt-alpha (sqrt(alpha)*z), and sqrt-omega (sensitivity check using
one-factor omega in place of alpha).

Outputs: (1) alpha and omega per scale and the correlation matrix (moderate-correlation
band .30 to .70), (2) pairwise "higher on which scale" changes, (3) profile
peak changes across all three scales, (4) a group-profile contrast between
schools, (5) bootstrap 95% intervals for the change rates.
"""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

SCALES = {'visual': ['x1', 'x2', 'x3'], 'textual': ['x4', 'x5', 'x6'], 'speed': ['x7', 'x8', 'x9']}
PAIRS = [('visual', 'textual'), ('visual', 'speed'), ('textual', 'speed')]
N_BOOT = 2000
RNG = np.random.default_rng(20261113)


def zs(x):
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)


def scale_scores(data):
    """Return (scores dict, alpha dict, omega dict) from a dataframe of tests."""
    sc, al, om = {}, {}, {}
    for name, cols in SCALES.items():
        X = zs(data[cols].values)
        k = X.shape[1]
        c = np.corrcoef(X, rowvar=False)
        rbar = (c.sum() - k) / (k * (k - 1))
        al[name] = k * rbar / (1 + (k - 1) * rbar)
        # one-factor omega for 3 indicators (exactly identified)
        r12, r13, r23 = c[0, 1], c[0, 2], c[1, 2]
        lam = np.sqrt(np.clip([r12 * r13 / r23, r12 * r23 / r13, r13 * r23 / r12], 1e-6, 0.999))
        om[name] = lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum())
        sc[name] = zs(X.mean(axis=1)[:, None])[:, 0]
    return sc, al, om


def versions(sc, al, om):
    names = list(SCALES)
    return {
        'z': {n: sc[n] for n in names},
        'kelley': {n: al[n] * sc[n] for n in names},
        'sqrt_alpha': {n: np.sqrt(al[n]) * sc[n] for n in names},
        'sqrt_omega': {n: np.sqrt(om[n]) * sc[n] for n in names},
    }


def change_rates(v):
    out = {}
    for a, b in PAIRS:
        base = np.sign(v['z'][a] - v['z'][b])
        for m in ('kelley', 'sqrt_alpha', 'sqrt_omega'):
            out[f'{a}>{b}|{m}'] = np.mean(np.sign(v[m][a] - v[m][b]) != base)
    names = list(SCALES)
    peak = {m: np.argmax(np.column_stack([v[m][n] for n in names]), axis=1) for m in v}
    low = {m: np.argmin(np.column_stack([v[m][n] for n in names]), axis=1) for m in v}
    for m in ('kelley', 'sqrt_alpha', 'sqrt_omega'):
        out[f'peak|{m}'] = np.mean(peak[m] != peak['z'])
        out[f'low|{m}'] = np.mean(low[m] != low['z'])
    return out


if __name__ == '__main__':
    d = pd.read_csv(DATA / 'holzinger_swineford39_data.csv')
    cols = sum(SCALES.values(), [])
    n_before = len(d)
    d = d.dropna(subset=cols).reset_index(drop=True)
    print(f'N = {len(d)} (dropped {n_before - len(d)} row(s) with a missing test score)')

    sc, al, om = scale_scores(d)
    print('\n=== Reliability by scale ===')
    for n in SCALES:
        print(f'{n:>8}: alpha = {al[n]:.3f}, omega (1-factor) = {om[n]:.3f}')
    comp = pd.DataFrame(sc)
    print('\n=== Scale correlations (moderate-correlation band .30 to .70) ===')
    print(comp.corr().round(3).to_string())

    v = versions(sc, al, om)
    rates = change_rates(v)

    print('\n=== Pairwise: share whose "higher on which scale" call differs from raw z ===')
    for a, b in PAIRS:
        print(f'{a} vs {b}: alpha gap = {abs(al[a] - al[b]):.3f} | ' +
              ' | '.join(f'{m} {100 * rates[f"{a}>{b}|{m}"]:.1f}%' for m in ('kelley', 'sqrt_alpha', 'sqrt_omega')))

    print('\n=== Profile: share whose highest or lowest scale changes vs raw z ===')
    for m in ('kelley', 'sqrt_alpha', 'sqrt_omega'):
        print(f'{m:>10}: highest scale changes {100 * rates[f"peak|{m}"]:.1f}%, lowest scale changes {100 * rates[f"low|{m}"]:.1f}%')

    # size of the flipped differences (are flips near ties?)
    print('\n=== Among sqrt-alpha flips: median absolute z-gap between the two scales (raw z metric) ===')
    for a, b in PAIRS:
        flip = np.sign(v['sqrt_alpha'][a] - v['sqrt_alpha'][b]) != np.sign(v['z'][a] - v['z'][b])
        gap = np.abs(v['z'][a] - v['z'][b])[flip]
        print(f'{a} vs {b}: n flipped = {flip.sum()}, median |gap| = {np.median(gap) if len(gap) else float("nan"):.2f} SD, max = {gap.max() if len(gap) else float("nan"):.2f} SD')

    # group-profile contrast: Grant-White minus Pasteur on (textual - visual)
    print('\n=== Group contrast: Grant-White minus Pasteur on the textual-minus-visual profile difference (Cohen d) ===')
    grp = (d['school'] == 'Grant-White').values
    for m, vv in v.items():
        diff = vv['textual'] - vv['visual']
        g1, g0 = diff[grp], diff[~grp]
        sp = np.sqrt(((len(g1) - 1) * g1.var(ddof=1) + (len(g0) - 1) * g0.var(ddof=1)) / (len(g1) + len(g0) - 2))
        print(f'{m:>10}: mean diff = {g1.mean() - g0.mean():+.3f}, d = {(g1.mean() - g0.mean()) / sp:+.3f}')

    # bootstrap intervals
    boots = []
    for _ in range(N_BOOT):
        bd = d.iloc[RNG.integers(0, len(d), len(d))]
        s_, a_, o_ = scale_scores(bd)
        boots.append(change_rates(versions(s_, a_, o_)))
    bt = pd.DataFrame(boots)
    print('\n=== Bootstrap 95% intervals (2000 resamples), sqrt-alpha change rates ===')
    for k in [f'{a}>{b}|sqrt_alpha' for a, b in PAIRS] + ['peak|sqrt_alpha', 'low|sqrt_alpha']:
        lo, hi = np.percentile(bt[k], [2.5, 97.5])
        print(f'{k:>28}: {100 * rates[k]:.1f}%  [{100 * lo:.1f}%, {100 * hi:.1f}%]')

    pd.DataFrame([rates]).T.rename(columns={0: 'rate'}).to_csv(RES / 'practical_illustration_rates_SUB4.csv')
