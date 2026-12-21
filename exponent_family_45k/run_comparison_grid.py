"""
Runs comparison_metrics.py's score_replication() across the full 90-condition
x 500-replication grid (same seeds as the earlier combining study, via
study1_data_generator's generate_condition), computing the four comparison
methods' per-replication corr(c_k,g) and slope_g_k, plus the cross-instrument
slope_ratio fairness index for each method. All closed-form (no IRT/CFA
fitting), so this runs in seconds despite the full grid size.
"""

import numpy as np
import pandas as pd

from study1_data_generator import N_LEVELS, RELIABILITY_PAIRS, RHO_LEVELS, N_REPLICATIONS
from comparison_metrics import score_replication

N_REPS = N_REPLICATIONS

rows = []
total_conditions = len(N_LEVELS) * len(RELIABILITY_PAIRS) * len(RHO_LEVELS)
n_done = 0
for N in N_LEVELS:
    for (omega1, omega2) in RELIABILITY_PAIRS:
        for rho in RHO_LEVELS:
            for rep in range(N_REPS):
                rows.append(score_replication(N, omega1, omega2, rho, rep))
            n_done += 1
            if n_done % 15 == 0:
                print(f'{n_done}/{total_conditions} conditions done', flush=True)

df = pd.DataFrame(rows)
df.to_csv('comparison_grid_results.csv', index=False)
print('Wrote comparison_grid_results.csv,', len(df), 'rows')
