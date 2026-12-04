"""
SUB4 practical illustration 2: self-report Likert data.

Real data: the 25 IPIP Big Five items ("bfi") from the psych R package
(SAPA project online sample, N = 2800, 6-point agree-disagree items, five
items per scale), as bundled in the pydataset Python package. Scales: A
(agreeableness), C (conscientiousness), E (extraversion), ES (emotional
stability = reverse-scored neuroticism items, so all scales share direction),
O (openness). Reverse-keyed items follow the dataset dictionary.
Rows with any missing item are dropped (listwise).

As in practical_illustration_SUB4.py, no ground truth exists. The script shows
what the choice of score changes: raw z, Kelley (alpha*z), sqrt-alpha
(sqrt(alpha)*z), and sqrt-omega (sensitivity check with one-factor omega).
"""

import itertools
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RES = ROOT / 'results'
RES.mkdir(exist_ok=True)
import pandas as pd

N_BOOT = 1000
RNG = np.random.default_rng(20261114)
ITEMS = {
    'A': ['A1', 'A2', 'A3', 'A4', 'A5'], 'C': ['C1', 'C2', 'C3', 'C4', 'C5'],
    'E': ['E1', 'E2', 'E3', 'E4', 'E5'], 'ES': ['N1', 'N2', 'N3', 'N4', 'N5'],
    'O': ['O1', 'O2', 'O3', 'O4', 'O5'],
}
# items to reverse so a high score means more of the trait named by the scale
REVERSE = ['A1', 'C4', 'C5', 'E1', 'E2', 'O2', 'O5'] + ['N1', 'N2', 'N3', 'N4', 'N5']
POINTS = 6
PAIRS = list(itertools.combinations(ITEMS, 2))


def zs(x):
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)


def paf_omega(R, iters=200):
    """One-factor omega from principal-axis factoring of correlation matrix R."""
    k = R.shape[0]
    h = 1 - 1 / np.diag(np.linalg.inv(R))
    for _ in range(iters):
        Rr = R.copy()
        np.fill_diagonal(Rr, h)
        w, v = np.linalg.eigh(Rr)
        lam = v[:, -1] * np.sqrt(max(w[-1], 1e-9))
        lam = lam * np.sign(lam.sum())
        h_new = np.clip(lam ** 2, 1e-4, 0.995)
        if np.max(np.abs(h_new - h)) < 1e-8:
            break
        h = h_new
    return lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum())


def scale_scores(d):
    sc, al, om = {}, {}, {}
    for name, cols in ITEMS.items():
        X = d[cols].values.astype(float)
        for j, c in enumerate(cols):
            if c in REVERSE:
                X[:, j] = (POINTS + 1) - X[:, j]
        k = X.shape[1]
        C = np.cov(X, rowvar=False)
        al[name] = k / (k - 1) * (1 - np.trace(C) / C.sum())
        om[name] = paf_omega(np.corrcoef(X, rowvar=False))
        sc[name] = zs(X.mean(axis=1)[:, None])[:, 0]
    return sc, al, om


def versions(sc, al, om):
    n = list(ITEMS)
    return {'z': {k: sc[k] for k in n},
            'kelley': {k: al[k] * sc[k] for k in n},
            'sqrt_alpha': {k: np.sqrt(al[k]) * sc[k] for k in n},
            'sqrt_omega': {k: np.sqrt(om[k]) * sc[k] for k in n}}


def rates(v):
    out = {}
    for a, b in PAIRS:
        base = np.sign(v['z'][a] - v['z'][b])
        for m in ('kelley', 'sqrt_alpha', 'sqrt_omega'):
            out[f'{a}>{b}|{m}'] = np.mean(np.sign(v[m][a] - v[m][b]) != base)
    names = list(ITEMS)
    for m in ('kelley', 'sqrt_alpha', 'sqrt_omega'):
        M = np.column_stack([v[m][n] for n in names])
        Z = np.column_stack([v['z'][n] for n in names])
        out[f'peak|{m}'] = np.mean(np.argmax(M, 1) != np.argmax(Z, 1))
        out[f'low|{m}'] = np.mean(np.argmin(M, 1) != np.argmin(Z, 1))
    return out


if __name__ == '__main__':
    d = pd.read_csv(DATA / 'bfi_psych.csv', index_col=0)
    allitems = sum(ITEMS.values(), [])
    n0 = len(d)
    d = d.dropna(subset=allitems).reset_index(drop=True)
    print(f'N = {len(d)} (dropped {n0 - len(d)} rows with a missing item)')

    sc, al, om = scale_scores(d)
    print('\n=== Reliability by scale ===')
    for n in ITEMS:
        print(f'{n:>3}: alpha = {al[n]:.3f}, omega (1-factor) = {om[n]:.3f}')
    R = pd.DataFrame(sc).corr()
    print('\n=== Scale correlations ===')
    print(R.round(3).to_string())
    inband = [(a, b) for a, b in PAIRS if 0.30 <= abs(R.loc[a, b]) <= 0.70]
    print('\nPairs inside the moderate-correlation band (.30 to .70):', inband)

    v = versions(sc, al, om)
    r = rates(v)
    print('\n=== Pairwise: share whose "higher on which scale" call differs from raw z ===')
    print(f'{"pair":>7} {"r":>6} {"alpha gap":>9} | {"kelley":>7} {"sqrt_alpha":>10} {"sqrt_omega":>10}')
    for a, b in PAIRS:
        mark = '*' if (a, b) in inband else ' '
        print(f'{a + " vs " + b:>7}{mark}{R.loc[a, b]:>6.2f} {abs(al[a] - al[b]):>9.3f} | '
              f'{100 * r[f"{a}>{b}|kelley"]:>6.1f}% {100 * r[f"{a}>{b}|sqrt_alpha"]:>9.1f}% {100 * r[f"{a}>{b}|sqrt_omega"]:>9.1f}%')
    print('(* = inside moderate-correlation band)')

    print('\n=== Profile across all five scales: share whose highest or lowest scale changes vs raw z ===')
    for m in ('kelley', 'sqrt_alpha', 'sqrt_omega'):
        print(f'{m:>10}: highest {100 * r[f"peak|{m}"]:.1f}%, lowest {100 * r[f"low|{m}"]:.1f}%')

    print('\n=== Among sqrt-alpha flips: median |z gap| for the largest-alpha-gap pair and the in-band pairs ===')
    show = sorted(PAIRS, key=lambda p: -abs(al[p[0]] - al[p[1]]))[:1] + inband
    for a, b in show:
        flip = np.sign(v['sqrt_alpha'][a] - v['sqrt_alpha'][b]) != np.sign(v['z'][a] - v['z'][b])
        gap = np.abs(v['z'][a] - v['z'][b])[flip]
        print(f'{a} vs {b}: n flipped = {flip.sum()}, median |gap| = {np.median(gap):.2f} SD, max = {gap.max():.2f} SD')

    print('\n=== Gender contrast (females minus males, Cohen d) on ES minus O ===')
    fem = (d['gender'] == 2).values
    for m, vv in v.items():
        diff = vv['ES'] - vv['O']
        g1, g0 = diff[fem], diff[~fem]
        sp = np.sqrt(((len(g1) - 1) * g1.var(ddof=1) + (len(g0) - 1) * g0.var(ddof=1)) / (len(g1) + len(g0) - 2))
        print(f'{m:>10}: mean diff = {g1.mean() - g0.mean():+.3f}, d = {(g1.mean() - g0.mean()) / sp:+.3f}')

    boots = []
    for _ in range(N_BOOT):
        bd = d.iloc[RNG.integers(0, len(d), len(d))]
        s_, a_, o_ = scale_scores(bd)
        boots.append(rates(versions(s_, a_, o_)))
    bt = pd.DataFrame(boots)
    print(f'\n=== Bootstrap 95% intervals ({N_BOOT} resamples), sqrt-alpha change rates ===')
    keys = [f'{a}>{b}|sqrt_alpha' for a, b in show] + ['peak|sqrt_alpha', 'low|sqrt_alpha']
    for k in keys:
        lo, hi = np.percentile(bt[k], [2.5, 97.5])
        print(f'{k:>20}: {100 * r[k]:.1f}%  [{100 * lo:.1f}%, {100 * hi:.1f}%]')

    pd.Series(r).to_csv(RES / 'practical_illustration_bfi_rates_SUB4.csv')
