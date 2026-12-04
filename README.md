# Comparing Scores Across Instruments of Unequal Reliability: Code, Data, and Results

This repository contains the code, data, and output files for the manuscript "Comparing Scores Across Instruments of Unequal Reliability: Calibration Versus Conditional Unbiasedness." Every number in the simulation and illustration sections can be regenerated from the scripts here. Script names carry the version suffix `_SUB4`.

## Requirements

Python 3.10 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Reproducing the results

```
bash run_all.sh
```

The script runs every analysis in manuscript order and writes to `results/`, with console output saved to `results/logs/`. Random streams are seeded from the design cell and replication indices, so a rerun reproduces the archived files to floating-point precision (largest absolute difference below 1e-13 in a test rerun with a newer NumPy release). A full run took about 12 minutes on a two-core machine.

## Layout

| Folder | Contents |
|---|---|
| `src/` | All analysis code. Scripts are run from inside `src/`, which `run_all.sh` handles. |
| `data/` | The two public datasets used in Section 5 (see `DATA_SOURCES.md`). |
| `results/` | Archived output CSV files and console logs. |

## Scripts by manuscript section

| Manuscript location | Script(s) | Output |
|---|---|---|
| Section 3.3 (slopes under rescaling) | `criterion_prototype_SUB4.py` | Console: calibration and conditional slopes for the square-root and disattenuated scores |
| Section 3.3 (identity with true-score linear conversion), Section 4.9 (disagreement between the two principled scores) | `equating_relation_SUB4.py` | Console |
| Data-generating model, Section 4.1 | `generator_SUB4.py` | Imported by the simulation scripts |
| Sections 4.1 to 4.5 and 4.9, Table 2 | `run_full_grid_SUB4.py`, `analyze_full_grid_SUB4.py` | `full_grid_SUB4_part_0_1.csv`, `full_grid_SUB4_part_1_10.csv`, `full_grid_SUB4_cell_summary.csv` |
| Section 4.6 (strength of correlated error) | `sweep_alpha_bias_rho_SUB4.py` | `sweep_alpha_bias_rho0.3_*.csv`, `sweep_alpha_bias_rho0.7_*.csv` |
| Section 4.7 (sample size and the exponent) | `exponent_sweep_SUB4.py`, `exponent_sweep_rho_SUB4.py` | `exponent_sweep_summary*_SUB4.csv`, `exponent_curve_*_SUB4.csv` |
| Section 4.8, Table 3 (bias across the scale) | `conditional_bias_SUB4.py`, `analyze_conditional_bias_SUB4.py` | `conditional_bias_*_SUB4.csv`, `conditional_bias_summary_SUB4.csv` |
| Sections 5.2 and 5.3, Table 4 | `practical_illustration_SUB4.py`, `practical_illustration_bfi_SUB4.py` | `practical_illustration_rates_SUB4.csv`, `practical_illustration_bfi_rates_SUB4.csv` |
| Section 5.4 (decision rule applied to the data) | `rule_check_illustrations_SUB4.py` | `rule_check_illustrations_SUB4.csv` |
| Exploratory pilots that preceded the full grid (not reported) | `pilot_SUB4.py`, `pilot2_SUB4.py`, `sweep_alpha_bias_SUB4.py` | `pilot_results_SUB4.csv`, `pilot2_results_SUB4.csv`, `sweep_alpha_bias_results_SUB4.csv` |

`comparison_metrics.py` and `study1_data_generator.py` are helper modules from an earlier version of the code. `criterion_prototype_SUB4.py` imports both, and other scripts import the alpha and standardization functions in `comparison_metrics.py`.

## Notation in the code

| Code | Manuscript |
|---|---|
| `rho` | correlation between constructs, φ |
| `g` (exponent sweep scripts) | exponent of reliability, γ |
| `alpha_hat`, `a` | estimated reliability (Cronbach's alpha), r̂ |
| `r`, exact reliability | reliability of the sum score, r |
| `sqrt_alpha` | square-root score, γ = 1/2 |
| `disatten` | disattenuated score, γ = −1/2 |
| `kelley` | Kelley estimate in observed-score units, γ = 1 |
| `cal_gap` | calibration gap |

## Notes

- Exact reliability in the simulation is the variance of the model-implied true sum score over the variance of the observed sum score within each dataset. It treats a stable shared factor as true-score variance and a nonrecurring shared factor as error, as described in Section 4.1.
- The real-data illustrations have no known true scores. They show how often the choice of score changes a conclusion and do not establish which score is correct.
