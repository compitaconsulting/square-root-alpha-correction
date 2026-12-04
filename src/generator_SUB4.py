"""
SUB4 data generator.

Extends the earlier generator (study1_data_generator.py, left unchanged) with
conditions examined in the study:
  - unequal item loadings within an instrument (congeneric items, so alpha
    underestimates omega),
  - shifted category thresholds per instrument (item difficulty differs;
    produces skew and floor or ceiling effects),
  - variable item count and number of response categories.

The latent structure keeps theta_k = sqrt(rho)*g + sqrt(1-rho)*s_k only to
fix the cross-instrument correlation. The evaluation criterion (see
metrics_SUB4.py) does NOT use g: it targets each instrument's own true
score T_k = E[total_k | theta_k], computed exactly from item response
probabilities, so no linear score-to-construct relation is assumed.
"""

import numpy as np
from scipy.stats import norm

BASE_SEED_SUB4 = 20261031


def loadings_for_omega(omega, p, pattern=None):
    """Standardized congeneric loadings lam = s*pattern with composite
    reliability omega = (sum lam)^2 / ((sum lam)^2 + sum(1 - lam^2)).
    pattern=None gives equal loadings (omega equals alpha for the latent items)."""
    pat = np.ones(p) if pattern is None else np.asarray(pattern, float)
    lo, hi = 1e-6, 0.99 / pat.max()
    for _ in range(80):
        s = (lo + hi) / 2
        lam = s * pat
        w = lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum())
        lo, hi = (s, hi) if w < omega else (lo, s)
    return s * pat


def cutpoints(points, shift=0.0, scale=1.0):
    """Normal-quantile cutpoints for equal-probability bins, then shifted and
    scaled. shift > 0 pushes responses toward the low categories (floor);
    shift < 0 toward the high categories (ceiling)."""
    return norm.ppf(np.arange(1, points) / points) * scale + shift


def true_total_mu(mu, sd, cuts):
    """E[mean item score] given item-level latent means mu (N, p) and residual
    sd (p,): exact, from item response probabilities."""
    z = (cuts[None, None, :] - mu[:, :, None]) / sd[None, :, None]
    p_ge = 1.0 - norm.cdf(z)                             # (N, p, points-1)
    return 1.0 + p_ge.sum(axis=2).mean(axis=1)


def true_total(theta, lam, cuts):
    """E[mean item score | theta] for the base (unidimensional) model."""
    return true_total_mu(lam[None, :] * theta[:, None], np.sqrt(1 - lam ** 2), cuts)


def generate(N, rho, spec1, spec2, rep, tag):
    """spec = dict(omega, p, points, shift, scale, pattern). Returns arrays for
    both instruments. `tag` (int) separates conditions in the seed stream."""
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED_SUB4, tag, rep]))
    g = rng.normal(0, 1, N)
    out = {'g': g}
    for k, spec in ((1, spec1), (2, spec2)):
        s = rng.normal(0, 1, N)
        theta = np.sqrt(rho) * g + np.sqrt(1 - rho) * s
        lam = loadings_for_omega(spec['omega'], spec['p'], spec.get('pattern'))
        cuts = cutpoints(spec['points'], spec.get('shift', 0.0), spec.get('scale', 1.0))
        p = spec['p']
        mode = spec.get('cluster_mode')
        if mode is None:
            x = lam[None, :] * theta[:, None] + rng.normal(0, 1, (N, p)) * np.sqrt(1 - lam ** 2)[None, :]
            T = true_total(theta, lam, cuts)
        else:
            # Shared cluster factor takes a fraction of each item's residual
            # variance (1 - lam^2). 'stable': the factor is part of the true
            # score (a second, replicable dimension), so alpha UNDERestimates
            # reliability. 'transient': the factor is occasion-specific error
            # shared within clusters (correlated errors), so alpha
            # OVERestimates reliability.
            frac = spec.get('cluster_frac', 0.4)
            n_cl = spec.get('n_clusters', 2)
            cl = np.arange(p) % n_cl
            d = np.sqrt(frac * (1 - lam ** 2))
            err = np.sqrt((1 - frac) * (1 - lam ** 2))
            u = rng.normal(0, 1, (N, n_cl))
            e = rng.normal(0, 1, (N, p)) * err[None, :]
            x = lam[None, :] * theta[:, None] + d[None, :] * u[:, cl] + e
            if mode == 'stable':
                mu = lam[None, :] * theta[:, None] + d[None, :] * u[:, cl]
                T = true_total_mu(mu, err, cuts)
            elif mode == 'transient':
                T = true_total_mu(lam[None, :] * theta[:, None], np.sqrt(1 - lam ** 2), cuts)
            else:
                raise ValueError(mode)
        items = np.digitize(x, cuts) + 1
        out[f'theta{k}'] = theta
        out[f'items{k}'] = items
        out[f'total{k}'] = items.mean(axis=1)
        out[f'T{k}'] = T
        out[f'lam{k}'] = lam
    return out


if __name__ == '__main__':
    s1 = dict(omega=0.75, p=8, points=7)
    s2 = dict(omega=0.75, p=8, points=7, shift=1.0)
    d = generate(1000, 0.5, s1, s2, rep=0, tag=0)
    for k in (1, 2):
        print(f'instrument {k}: mean total = {d[f"total{k}"].mean():.2f}, '
              f'sd = {d[f"total{k}"].std(ddof=1):.2f}, '
              f'corr(total, T) = {np.corrcoef(d[f"total{k}"], d[f"T{k}"])[0, 1]:.3f}')
    d2 = generate(1000, 0.5, s1, s2, rep=0, tag=0)
    print('reproducible:', np.array_equal(d['items1'], d2['items1']))
