"""
POMP (percentage of maximum possible) baseline for Study 1 (Task 1.6).

The naive comparison procedure every tier is meant to improve on: rescale
each instrument's summary score to a 0-100 percentage of its maximum
possible value, with no standardization and no reliability weighting, then
average the two instruments' POMP scores unweighted. This matches Model
Spec Section 4 and this project's own methodology document, which frames
POMP averaging as the status-quo approach researchers use absent a
principled combination framework.
"""

import numpy as np


def pomp_transform(total, lo=1, hi=7):
    """Percentage of maximum possible for a summary score on a fixed [lo, hi] scale."""
    return (total - lo) / (hi - lo) * 100


def pomp_baseline(total1, total2, lo1=1, hi1=7, lo2=1, hi2=7, return_diagnostics=False):
    """
    Args:
        total1, total2: (N,) summary scores on their respective instrument's scale.
        lo1, hi1, lo2, hi2: the fixed min/max of each instrument's summary-score
            metric (both default to 1-7, matching every instrument in this
            project's simulation; pass explicit bounds for other scales, e.g.
            ATDP-O's 0-120 range from Study 0).
        return_diagnostics: if True, also return the two POMP-transformed components.

    Returns:
        composite: (N,) array, the unweighted average of the two POMP scores (0-100 scale).
        diagnostics (optional): dict with 'pomp1', 'pomp2'.
    """
    pomp1 = pomp_transform(total1, lo1, hi1)
    pomp2 = pomp_transform(total2, lo2, hi2)
    composite = (pomp1 + pomp2) / 2
    if return_diagnostics:
        return composite, {'pomp1': pomp1, 'pomp2': pomp2}
    return composite


if __name__ == '__main__':
    from study1_data_generator import generate_condition

    print('=== Self-test: POMP baseline recovery of the true general factor g, across conditions ===')
    print(f'{"N":>5} {"omega1":>7} {"omega2":>7} {"rho":>5} | {"corr(POMP, g)":>14}')
    for N in [100, 1000]:
        for omega1, omega2 in [(0.60, 0.60), (0.90, 0.90), (0.60, 0.90)]:
            for rho in [0.10, 0.50, 0.90]:
                d = generate_condition(N, omega1, omega2, rho, replication=0)
                composite = pomp_baseline(d['total1'], d['total2'])
                corr = np.corrcoef(composite, d['g'])[0, 1]
                print(f'{N:>5} {omega1:>7.2f} {omega2:>7.2f} {rho:>5.2f} | {corr:>14.3f}')

    print('\nNote: POMP is a fixed, unweighted 50/50 average regardless of reliability, unlike Tier 3, which now shifts '
          'its weights under the asymmetric pairs added in D-052. See tier3_reliability_weighted.py\'s self-test for the '
          'side-by-side comparison; a single-replication spot check there found the weight shift did not translate into '
          'a visibly different recovery correlation for the asymmetric pair tested, a result Task 1.7\'s full 500-replication '
          'grid needs to confirm or overturn before treating it as a stable finding.')
