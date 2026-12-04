#!/usr/bin/env bash
# Reproduce every result reported in the manuscript. Run from the repository root:
#   bash run_all.sh
# Seeds are fixed, so each run rewrites the files in results/ with identical values.
set -euo pipefail
cd "$(dirname "$0")/src"
mkdir -p ../results/logs
# run SCRIPT [ARGS...]: runs a script and saves its console output to results/logs/
run() { local name; name="$(basename "$1" .py)${2:+_$2}${3:+_$3}"; python "$@" | tee "../results/logs/${name}.txt"; }

# Section 3: numerical checks of the theory (print to the console only)
run criterion_prototype_SUB4.py
run equating_relation_SUB4.py

# Section 4.1 to 4.5 and 4.9, Table 2: full grid (240 cells x 500 replications)
run run_full_grid_SUB4.py 0 1
run run_full_grid_SUB4.py 1 10
run analyze_full_grid_SUB4.py

# Section 4.6: strength of correlated error, at phi = .3 and .7
for RHO in 0.3 0.7; do
  for SC in A_both_transient B_opposite C_one_sided; do
    run sweep_alpha_bias_rho_SUB4.py "$RHO" "$SC"
  done
done

# Section 4.7: exponent that minimizes the gap, at phi = .3, .5, and .7
run exponent_sweep_SUB4.py
run exponent_sweep_rho_SUB4.py 0.3
run exponent_sweep_rho_SUB4.py 0.7

# Section 4.8, Table 3: bias across the scale
run conditional_bias_SUB4.py baseline unequal_loadings floor_ceiling transient_both combined_stress
run analyze_conditional_bias_SUB4.py

# Section 5, Table 4: illustrations with public data
run practical_illustration_SUB4.py
run practical_illustration_bfi_SUB4.py
run rule_check_illustrations_SUB4.py

# Exploratory pilots that preceded the full grid (not reported in the manuscript)
run pilot_SUB4.py
run pilot2_SUB4.py
run sweep_alpha_bias_SUB4.py
