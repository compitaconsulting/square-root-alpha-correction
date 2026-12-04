"""
SUB4 rule check on the two real datasets. With no ground truth, omega (one-factor)
stands in for true reliability. For each scale pair the script reports the raw z
gap |sqrt(r1) - sqrt(r2)| (r = alpha) and the predicted square-root gap
|b1 - b2| with b_k = sqrt(omega_k / alpha_k). The rule favors the square-root
score when the second is smaller. Omega is a proxy, not the truth.
"""
import itertools
import numpy as np
import pandas as pd
import practical_illustration_SUB4 as hs
import practical_illustration_bfi_SUB4 as bf

rows = []
d = pd.read_csv(hs.DATA / 'holzinger_swineford39_data.csv')
_, al, om = hs.scale_scores(d)
src = [('Holzinger-Swineford', al, om)]
d = pd.read_csv(bf.DATA / 'bfi_psych.csv', index_col=0)
d = d.dropna(subset=sum(bf.ITEMS.values(), [])).reset_index(drop=True)
out = bf.scale_scores(d)
src.append(('bfi', out[1], out[2]))
for name, al, om in src:
    for a, b in itertools.combinations(al, 2):
        raw = abs(np.sqrt(al[a]) - np.sqrt(al[b]))
        bb = abs(np.sqrt(om[a] / al[a]) - np.sqrt(om[b] / al[b]))
        rows.append(dict(dataset=name, pair=f'{a}-{b}', raw_gap=raw, sqrt_gap_pred=bb, ratio=bb / raw,
                         rule_favors_sqrt=bb < raw))
r = pd.DataFrame(rows)
r.to_csv(hs.RES / 'rule_check_illustrations_SUB4.csv', index=False)
print(r.round(4).to_string(index=False))
