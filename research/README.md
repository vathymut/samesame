# Research notes

These notes support the shared terms in [Reference](../docs/reference/index.md#terms) and the [API reference](../docs/reference/api.md). They were compiled on 2026-12-03 from primary documentation and source code. Each file quotes the source wording and gives URLs.

The API later renamed the two-sample arguments from `source`/`target` to `reference`/`candidate`. Some notes quote the earlier project docs; the source-package quotes are unchanged.

They are working notes, not user-facing pages. Do not add them to the MkDocs nav.

| File | Covers |
|---|---|
| `mann-whitney-language.md` | SciPy, statsmodels, R `stats`/`coin`/`rstatix`, Stata `ranksum`, Julia `HypothesisTests.jl` |
| `dsos-language.md` | R `dsos`, the UAI 2022 paper, CRAN vignettes, author blog |
| `delong-language.md` | R `pROC`/`precrec`, Stata `roccomp`, Python `MLstatkit`, MedCalc |
| `venkatraman-language.md` | R `pROC`/`clinfun`/`nsROC`, the 1996 Biometrika paper, Krzanowski and Hand |

Points that changed the docs:

- The R `dsos` package calls its statistic the weighted AUC (WAUC). "Tail-weighted AUC" is this package's name, not upstream language.
- The paired Venkatraman statistic is a sum over rank thresholds, not an integral. pROC's paper uses "integrated" loosely.
- The documented DeLong null is equality of the two AUCs. The covariance term is what makes the test paired.
- Mann–Whitney documentation uses at least four different nulls: equal distributions, location shift, zero median difference, and a probabilistic index of 0.5.
- Python, Stata, and Julia have no documented implementations of the paired Venkatraman test. Stata `roccomp` compares areas, not whole curves.
- No documented Julia implementation of DeLong was found.
