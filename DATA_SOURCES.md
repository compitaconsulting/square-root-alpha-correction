# Data sources

## data/holzinger_swineford39_data.csv

Nine mental ability tests (x1 to x9) for 301 seventh- and eighth-grade students in two schools (Pasteur and Grant-White), scored in the manuscript as three scales: visual (x1 to x3), textual (x4 to x6), and speed (x7 to x9).

- Original study: Holzinger, K. J., & Swineford, F. (1939). *A study in factor analysis: The stability of a bi-factor solution* (Supplementary Educational Monographs, No. 48). University of Chicago Press.
- Copy used here: the nine-test file distributed with the `semopy` Python package (version 2.3.11, `semopy/examples/holzinger_swineford39_data.csv`). The same nine-variable subset is distributed as `HolzingerSwineford1939` in the R package `lavaan`.

## data/bfi_psych.csv and data/bfi_psych_dictionary.csv

Twenty-five five-factor personality items (five per factor) from the International Personality Item Pool, rated on a six-point scale, with gender, education, and age, for 2,800 respondents. The manuscript analyzes the 2,436 respondents with complete item data.

- Item pool: Goldberg, L. R. (1999). A broad-bandwidth, public domain, personality inventory measuring the lower-level facets of several five-factor models. In I. Mervielde, I. Deary, F. De Fruyt, & F. Ostendorf (Eds.), *Personality psychology in Europe* (Vol. 7, pp. 7–28). Tilburg University Press.
- Data collection: Revelle, W., Wilt, J., & Rosenthal, A. (2010). Individual differences in cognition: New methods for examining the personality-cognition link. In A. Gruszka, G. Matthews, & B. Szymura (Eds.), *Handbook of individual differences in cognition: Attention, memory, and executive control* (pp. 27–49). Springer. https://doi.org/10.1007/978-1-4419-1210-7_2
- Copy used here: the `bfi` dataset of the R package `psych`, obtained through the `pydataset` Python package (version 0.2.0), which redistributes it from R.
- The dataset is not the Big Five Inventory of John and colleagues; the two share an abbreviation only.

## Scoring

Reverse-keyed items were recoded following `bfi_psych_dictionary.csv`, and the neuroticism items were reversed to form emotional stability. Scale scores in both datasets are means of the standardized item or test scores within the sample.
