# An Exponent Family for Cross-Instrument Score Comparison

Code, data, and reproduction scripts for the paper deriving and testing a reliability-corrected method for comparing scores across two validated psychometric instruments.

**The problem.** Comparing a person's score on two related instruments, a math anxiety scale and a reading anxiety scale, for example, usually means rescaling both to a percentage-of-maximum or a z-score and reading the gap directly. Neither rescaling accounts for each instrument's own reliability, so a fixed score gap can mean something different depending on which instrument produced it.

**The fix.** The paper places raw z, Kelley's classical true-score estimator, and a new square-root-alpha correction on one continuum: each instrument's z-score raised to a power *e* equal to its own estimated reliability. Raw z sits at *e* = 0, the square-root correction at *e* = 0.5, and Kelley's estimator at *e* = 1. Population-level fairness bias reaches zero exactly at *e* = 0.5.

**The test.** A 45,000-dataset bifactor Monte Carlo simulation confirms the square-root correction outperforms POMP, raw z, and Kelley on fairness with no cost to accuracy, and shows that Kelley's classical correction, borrowed from single-instrument true-score estimation, actually makes cross-instrument comparisons less fair than applying no correction at all.

Every reported statistic in the paper is reproducible from the scripts in this repository, run in order from a fixed random seed. See [README.md](./README.md) for setup, file descriptions, and the section-to-script map.
