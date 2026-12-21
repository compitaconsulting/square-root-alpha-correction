# Main Simulation: 45,000 Datasets

This folder reproduces the main results of the manuscript "An Exponent Family for Cross-Instrument Score Comparison: Fairness When Reliabilities Diverge": the 90-condition bifactor Monte Carlo simulation (500 replications per condition), the exponent-family sweep, the robustness checks, and the literature-calibrated synthetic pairs.

## Requirements

Python 3.9 or later with numpy, pandas, scipy, and openpyxl.

## Reproducing the results

Run from inside this folder, in this order:

```
python run_comparison_grid.py          # writes comparison_grid_results.csv (about 1 minute)
python comparison_significance_test.py # writes the condition-level means and paired tests
python verify_kelley_mechanism.py
python reproduce_revision_figures.py
python robustness_checks.py
python test_comparison_real_data.py
python extended_validity_grid.py      # Appendix simulation (about 30 seconds)
```

Every simulated dataset is generated from a fixed seed (`BASE_SEED` in `study1_data_generator.py`). A rerun matched the archived `comparison_grid_results.csv` to within 5e-8, the rounding of the archived values, and reproduced every figure listed below.

## Script map

| Manuscript location | Script | Output |
|---|---|---|
| Section 3.1 (data-generating model, design grid, seeds) | `study1_data_generator.py` | Imported by the other scripts |
| Section 3.3 (the four scoring methods) | `comparison_metrics.py` | Imported by `run_comparison_grid.py` |
| Sections 3.4 and 5.2 (mechanism checks) | `verify_kelley_mechanism.py` | Console |
| Section 4.1 (correlation invariance) | `reproduce_revision_figures.py` | Console |
| Sections 4.2 and 4.3 (fairness comparison, reliability-gap breakdown) | `comparison_significance_test.py`, `reproduce_revision_figures.py` | `comparison_significance_results.csv`, `comparison_condition_level_means.csv`, console |
| Table 1 and Figure 1 (exponent-family sweep, empirical minimum at e = 0.465) | `reproduce_revision_figures.py` | Console |
| Section 4.4, checks 1 to 3 (Wilcoxon test, rho = .10 removed, N = 100) | `robustness_checks.py` | Console |
| Section 4.4, check 4 (conditions with rho from .30 to .70) | `reproduce_revision_figures.py` | Console |
| Section 4.5 (literature-calibrated synthetic pairs) | `test_comparison_real_data.py` | Console |
| Section 6 (reverse regression direction) | `reproduce_revision_figures.py` | Console |
| Appendix (instruments that differ in validity as well as reliability; 36,000 datasets) | `extended_validity_grid.py` | `extended_validity_results.csv`, `extended_validity_condition_means.csv`, console |

## Data files

- `comparison_grid_results.csv`: one row per replication (45,000 rows), with each method's correlation with g, slope, slope ratio, and log absolute ratio for both instruments.
- `comparison_condition_level_means.csv`: the 90 condition-level means used for the paired tests.
- `comparison_significance_results.csv`: paired t-tests of the square-root-alpha score against each alternative.
- `extended_validity_results.csv` and `extended_validity_condition_means.csv`: the Appendix simulation, one row per replication and one row per condition.
- `Synthetic_Dataset_Study0.xlsx`: the reconstructed instrument pairs (N = 2,000 per pair) used in Section 4.5. The values are simulated from published means, standard deviations, and correlations and are not respondent data; the README sheet in the workbook lists the sources.
