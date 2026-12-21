"""
Real-pair validation of the sqrt-alpha comparison correction, parallel to
test_gls_real_data.py's validation of the GLS composite.

No true-g ground truth exists for real published instrument data, so the
simulation's direct fairness metric (slope_g_1 vs slope_g_2) cannot be
recomputed here. What CAN be checked on real data: the sqrt-alpha correction
factor is a deterministic function of alpha1 and alpha2 alone
(sqrt(alpha1)/sqrt(alpha2)), so its practical size for real, literature-
calibrated instrument pairs can be computed directly and compared against
the uncorrected alternatives (raw z, which applies no correction, i.e., an
implicit ratio of 1.0). This answers the practical question: given the
reliability gaps actually observed between published instruments in this
literature, does the correction move real scores by an amount that would
plausibly change a reported comparison, or is it negligible, as the GLS
weighting correction turned out to be for these same three pairs?

Also reports, per pair, how many individuals in the reconstructed sample
would have their RELATIVE standing on the two instruments (i.e., who scores
"higher" once both are placed on the comparison scale) reclassified by
switching from raw z-score comparison to sqrt-alpha comparison.
"""

import openpyxl
import numpy as np

ALPHAS = {
    'LGBT_DOCSS_BK': 0.83,
    'LGBT_DOCSS_CP': 0.88,
    'LGB_CSI_Assessment': 0.877,
    'RWA_15item': 0.85,
    'SDO6_16item': 0.86,
}

PAIRS = [
    ('Pair2a_BK_x_LGBCSI-AS', 'LGBT_DOCSS_BK', 'LGB_CSI_Assessment', 'Bidell (2017) Study 3'),
    ('Pair2b_CP_x_LGBCSI-AS', 'LGBT_DOCSS_CP', 'LGB_CSI_Assessment', 'Bidell (2017) Study 3'),
    ('Pair3_RWA_x_SDO6', 'RWA_15item', 'SDO6_16item', 'Akrami & Ekehammar (2006)'),
]


def _standardize(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std(ddof=1)


wb = openpyxl.load_workbook('Synthetic_Dataset_Study0.xlsx', read_only=True, data_only=True)

print(f'{"Pair":<28} {"alpha1":>7} {"alpha2":>7} {"gap":>6} | {"sqrt(a1)":>9} {"sqrt(a2)":>9} | '
      f'{"correction factor":>18} | {"pct scores flipped":>18}')

rows_out = []
for sheet, col1, col2, source in PAIRS:
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    data = rows[1:]
    i1 = header.index(col1)
    i2 = header.index(col2)
    total1 = np.array([r[i1] for r in data], dtype=float)
    total2 = np.array([r[i2] for r in data], dtype=float)

    z1, z2 = _standardize(total1), _standardize(total2)
    a1, a2 = ALPHAS[col1], ALPHAS[col2]
    gap = abs(a1 - a2)

    sqrt_a1, sqrt_a2 = np.sqrt(a1), np.sqrt(a2)
    correction_factor = sqrt_a1 / sqrt_a2  # how much sqrt-alpha rescales instrument 1 relative to raw z

    sa1 = sqrt_a1 * z1
    sa2 = sqrt_a2 * z2

    # "Who is higher": for each person, compare their z-score comparison
    # outcome (z1 > z2?) against their sqrt-alpha comparison outcome
    # (sa1 > sa2?). Since both instruments are on independently standardized
    # scales in a within-subject comparison design, this simulates each
    # person compared against the sample mean gap; more informative is a
    # matched-pairs style reclassification using each score against the
    # OTHER instrument's distribution, which requires the two scores to be
    # on a common scale (which is exactly the comparison problem). We report
    # the simplest version: does person i's z-score rank on instrument 1
    # exceed their z-score rank on instrument 2, and does that flip once
    # sqrt-alpha is applied.
    z_higher_on_1 = z1 > z2
    sa_higher_on_1 = sa1 > sa2
    pct_flipped = 100.0 * np.mean(z_higher_on_1 != sa_higher_on_1)

    print(f'{sheet:<28} {a1:>7.3f} {a2:>7.3f} {gap:>6.3f} | {sqrt_a1:>9.4f} {sqrt_a2:>9.4f} | '
          f'{correction_factor:>18.4f} | {pct_flipped:>17.2f}%')

    rows_out.append(dict(sheet=sheet, source=source, alpha1=a1, alpha2=a2, gap=gap,
                          correction_factor=correction_factor, pct_flipped=pct_flipped, N=len(total1)))

print()
print('=== Interpretation ===')
print('correction factor = sqrt(alpha1)/sqrt(alpha2): the multiplicative adjustment')
print('sqrt-alpha comparison applies to instrument 1 relative to a raw z-score comparison.')
print('A factor of 1.000 means no correction is needed (equal reliability); values further')
print('from 1.000 mean raw z-score comparison would misstate relative standing more.')
print()
for r in rows_out:
    pct_dev = abs(1 - r['correction_factor']) * 100
    print(f"{r['sheet']}: reliability gap = {r['gap']:.3f}, correction factor deviates "
          f"{pct_dev:.2f}% from 1.0, changes cross-instrument 'who is higher' classification "
          f"for {r['pct_flipped']:.2f}% of the N={r['N']} reconstructed sample")
