"""
Study 1 synthetic data generator (Task 1.2, revised per D-052 to add
asymmetric-reliability conditions).

Implements the data-generating model specified in Task 1.1 (see the "Study 1
Model Spec" sheet in Testing_Task_Log.xlsx). This module generates item-level
and summary-score-level data for one simulation condition (N, omega1, omega2,
rho) and one replication, under a bifactor structure with a shared general
factor g (the recovery target for Tasks 1.3-1.8) and two instrument-specific
factors.

REVISION (D-052): the original design gave both instruments the same
reliability in every condition, which made Tier 3 (reliability-weighted
composite) mathematically indistinguishable from the POMP baseline across
the entire grid (D-051). Reliability is now specified as a PAIR (omega1,
omega2) per instrument, drawn from RELIABILITY_PAIRS below, which includes
three symmetric pairs (matching the original design, kept for continuity)
and three asymmetric pairs spanning small and large reliability gaps.

Reproducibility: every (N, reliability_pair, rho, replication) combination
maps to an independent, deterministic random stream via numpy's
SeedSequence entropy mixing, per Model Spec Section 7. Re-running
generate_condition() with the same arguments always reproduces the same
dataset.
"""

import numpy as np
from scipy.stats import norm

BASE_SEED = 20260719  # fixed base seed for the whole Study 1 grid

# Condition levels, in the exact order used to build the index used for seeding.
N_LEVELS = [100, 300, 1000]

# (omega1, omega2) pairs. Order matters for indexing/seeding - do not reorder
# once any grid results have been generated with this list.
RELIABILITY_PAIRS = [
    (0.60, 0.60),  # symmetric-low
    (0.75, 0.75),  # symmetric-medium
    (0.90, 0.90),  # symmetric-high
    (0.60, 0.75),  # asymmetric-small-gap (low base)
    (0.75, 0.90),  # asymmetric-small-gap (high base)
    (0.60, 0.90),  # asymmetric-large-gap
]

RHO_LEVELS = [0.10, 0.30, 0.50, 0.70, 0.90]
P_ITEMS = 8          # items per instrument (fixed, not manipulated - D-037)
LIKERT_POINTS = 7    # response categories per item
N_REPLICATIONS = 500  # per condition (D-040)


def compute_loading(omega, p=P_ITEMS):
    """Item loading a that yields exact target composite reliability omega
    for p standardized congeneric items with equal loading a (Model Spec Section 2)."""
    return np.sqrt(omega / (omega + p * (1 - omega)))


def _likert_cutpoints(points=LIKERT_POINTS):
    """Standard-normal quantiles splitting the distribution into `points` equal-
    probability bins. Each generated item is marginally N(0,1) (a linear
    combination of independent standard normals with loading^2 + (1-loading^2) = 1),
    so these cutpoints are fixed constants, not condition-dependent."""
    return norm.ppf(np.arange(1, points) / points)


def _discretize(x, cutpoints):
    """Map continuous standard-normal item scores to integer Likert categories 1..len(cutpoints)+1."""
    return np.digitize(x, cutpoints) + 1


def condition_seed(n_idx, pair_idx, rho_idx, replication):
    """Deterministic child seed for one (N, reliability_pair, rho, replication) cell,
    derived from BASE_SEED via SeedSequence entropy mixing (Model Spec Section 7)."""
    ss = np.random.SeedSequence(entropy=[BASE_SEED, n_idx, pair_idx, rho_idx, replication])
    return ss


def generate_condition(N, omega1, omega2, rho, replication, p=P_ITEMS, likert_points=LIKERT_POINTS):
    """Generate one replication of item-level and summary-score data for one
    (N, omega1, omega2, rho) condition. (omega1, omega2) must be one of the
    pairs in RELIABILITY_PAIRS.

    Returns a dict with:
      g              : (N,) true general factor (recovery target for Tasks 1.3-1.8)
      theta1, theta2 : (N,) true instrument-level constructs, corr(theta1,theta2) ~= rho
      items1, items2 : (N, p) discretized Likert item responses (1..likert_points) per instrument
      total1, total2 : (N,) summary scores (mean of discretized items, on the 1..likert_points metric)
      a1, a2         : item loadings used for instrument 1 and 2 (diagnostic)
      meta           : dict of the condition parameters and the seed used
    """
    n_idx = N_LEVELS.index(N)
    pair_idx = RELIABILITY_PAIRS.index((omega1, omega2))
    rho_idx = RHO_LEVELS.index(rho)
    seed = condition_seed(n_idx, pair_idx, rho_idx, replication)
    rng = np.random.default_rng(seed)

    g = rng.normal(0, 1, N)
    s1 = rng.normal(0, 1, N)
    s2 = rng.normal(0, 1, N)
    theta1 = np.sqrt(rho) * g + np.sqrt(1 - rho) * s1
    theta2 = np.sqrt(rho) * g + np.sqrt(1 - rho) * s2

    a1 = compute_loading(omega1, p)
    a2 = compute_loading(omega2, p)
    err_sd1 = np.sqrt(1 - a1**2)
    err_sd2 = np.sqrt(1 - a2**2)
    x1_cont = a1 * theta1[:, None] + rng.normal(0, err_sd1, (N, p))
    x2_cont = a2 * theta2[:, None] + rng.normal(0, err_sd2, (N, p))

    cutpoints = _likert_cutpoints(likert_points)
    items1 = _discretize(x1_cont, cutpoints)
    items2 = _discretize(x2_cont, cutpoints)

    total1 = items1.mean(axis=1)
    total2 = items2.mean(axis=1)

    return {
        'g': g, 'theta1': theta1, 'theta2': theta2,
        'items1': items1, 'items2': items2,
        'total1': total1, 'total2': total2,
        'a1': a1, 'a2': a2,
        'meta': {'N': N, 'omega1': omega1, 'omega2': omega2, 'rho': rho, 'p': p,
                  'likert_points': likert_points, 'replication': replication,
                  'seed_entropy': [BASE_SEED, n_idx, pair_idx, rho_idx, replication]},
    }


def _item_reliability(items):
    """Cronbach's alpha computed directly from generated item data, for validation
    against the target omega used to build the loading."""
    item_var = items.var(axis=0, ddof=1)
    total_var = items.sum(axis=1).var(ddof=1)
    p = items.shape[1]
    alpha = (p / (p - 1)) * (1 - item_var.sum() / total_var)
    return alpha


if __name__ == '__main__':
    print('=== Self-test: generate one replication per corner condition and validate ===')
    print(f'{"N":>5} {"omega1":>7} {"omega2":>7} {"rho":>5} | {"achieved alpha1":>16} | {"achieved alpha2":>16} | {"achieved corr(theta1,theta2)":>28} | {"achieved corr(total1,total2)":>28}')
    for N in [N_LEVELS[0], N_LEVELS[-1]]:
        for pair in [RELIABILITY_PAIRS[0], RELIABILITY_PAIRS[2], RELIABILITY_PAIRS[5]]:  # symmetric-low, symmetric-high, asymmetric-large-gap
            for rho in [RHO_LEVELS[0], RHO_LEVELS[2], RHO_LEVELS[-1]]:
                omega1, omega2 = pair
                d = generate_condition(N, omega1, omega2, rho, replication=0)
                alpha1 = _item_reliability(d['items1'])
                alpha2 = _item_reliability(d['items2'])
                corr_theta = np.corrcoef(d['theta1'], d['theta2'])[0, 1]
                corr_total = np.corrcoef(d['total1'], d['total2'])[0, 1]
                print(f'{N:>5} {omega1:>7.2f} {omega2:>7.2f} {rho:>5.2f} | {alpha1:>16.3f} | {alpha2:>16.3f} | {corr_theta:>28.3f} | {corr_total:>28.3f}')

    print('\n=== Reproducibility check ===')
    d1 = generate_condition(300, 0.75, 0.75, 0.50, replication=7)
    d2 = generate_condition(300, 0.75, 0.75, 0.50, replication=7)
    print('Identical on repeat call:', np.array_equal(d1['g'], d2['g']) and np.array_equal(d1['items1'], d2['items1']))
    d3 = generate_condition(300, 0.75, 0.75, 0.50, replication=8)
    print('Different replication produces different data:', not np.array_equal(d1['g'], d3['g']))

    print('\n=== Asymmetry check: instrument 1 and 2 alphas differ under an asymmetric pair ===')
    d4 = generate_condition(1000, 0.60, 0.90, 0.50, replication=0)
    print(f"omega1=0.60, omega2=0.90 -> achieved alpha1={_item_reliability(d4['items1']):.3f}, alpha2={_item_reliability(d4['items2']):.3f}")
