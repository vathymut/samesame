# `roc_curve_difference` (Venkatraman-Begg)

The headline numbers tie. The models still disagree — at your cutoff, the trade-off between catching cases and false alarms differs. `roc_curve_difference` finds that hidden fight.

Use `roc_curve_difference` to compare two models' receiver operating characteristic (ROC) curves on the same cases. The test is also known as the Venkatraman-Begg test. It can find different trade-offs across cutoffs even when the two AUROC values are equal. It has more power than an AUROC comparison when the curves cross with similar areas. Use `auroc_difference` when overall AUROC is the question.

| | |
|---|---|
| Question | Are the two ROC curves identical at every operating point? |
| Inputs | `labels` known outcomes; predictions from `candidate` and `reference` for the same cases |
| Run | `roc_curve_difference(labels, candidate, reference, ...)` |
| `statistic` | Non-negative sum of the absolute differences in total errors across rank thresholds |
| `test_id` | `roc_curve_difference` |
| `method` | `permutation` |
| `alternative` | `greater` (fixed; no parameter) |

```python
import numpy as np
import samesame as ss

labels = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

shape = ss.roc_curve_difference(
    labels=labels,
    candidate=candidate,
    reference=reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"{shape.pvalue:.3f} {shape.statistic:.1f}")
```

Expected output: p-value `0.250` and curve-gap statistic `4.0`. A small p-value suggests that the curves differ under the within-case exchangeability null.

## Null and statistic

The null says the two scorers are interchangeable: swap them inside any case and nothing changes. The test holds the outcomes fixed and swaps the two predictions within each case. Its permutation null assumes that candidate and reference scores are exchangeable within each case.

`statistic` is the non-negative sum of absolute gaps between the empirical ROC curves at rank thresholds; it is `0.0` for identical curves. At each threshold, the gap compares the total number of errors each score makes: cases ranked at or below the threshold plus controls ranked above it. The statistic sums the absolute differences over the thresholds. Larger gaps count as more extreme. pROC describes the method as an integrated absolute difference, but its paired code sums. Only the unpaired extension integrates.

Each score is ranked within its own model, from 1 to the sample size; the thresholds run over those ranks. For the six observations in the example:

| `k` | Candidate errors | Reference errors | Absolute gap |
|---|---|---|---|
| 1 | 2 | 2 | 0 |
| 2 | 1 | 2 | 1 |
| 3 | 0 | 2 | 2 |
| 4 | 1 | 2 | 1 |
| 5 | 2 | 2 | 0 |
| 6 | 3 | 3 | 0 |

The statistic is the sum of the last column: `4.0`. A small p-value means the curves differ at one or more operating points; use `auroc_difference` when the question is which model has the higher AUROC.

## Edge cases

- `labels` must contain both `0` and `1`; `labels`, `candidate`, and `reference` must be non-empty 1-D arrays of the same length.
- Tied predictions receive midranks (the average rank of the tied observations). The test does not add random jitter.
- The curve gap cannot be negative. The result reports `alternative="greater"` because larger gaps count as more extreme. This matches the `alternative` passed to SciPy.
- The statistic is a raw count on the rank-threshold scale. Values are not comparable across packages that normalize the gap differently.
- This test runs permutation inference only. No asymptotic mode is documented in the reference implementations.

## Also known as

- Venkatraman–Begg test (paired design)
- Venkatraman's test for two paired ROC curves
- `statistic = "VK"` in the R package `nsROC`

The unpaired extension is Venkatraman (2000), a different procedure.

## Other implementations

- R [`pROC::roc.test(..., method = "venkatraman")`](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html) documents the null as "the two curves are perfectly superposed" and returns the statistic `E`. It reports no AUC estimate for this method because the test compares curves, not AUC values, and labels the comparison "difference in at least one ROC operating point".
- R [`clinfun::roc.perm.test(marker, status, marker2 = ...)`](https://search.r-project.org/CRAN/refmans/clinfun/html/roc.perm.test.html) reports a normalized statistic.
- R [`nsROC::compareROCdep(..., statistic = "VK")`](https://cran.r-project.org/web/packages/nsROC/index.html) supports paired comparisons of more than two markers.
- No Python, Stata, or Julia implementation was found. Stata `roccomp` compares ROC areas, not whole curves.

## Reference

Venkatraman, E. S., and Begg, C. B. (1996). A distribution-free procedure for comparing receiver operating characteristic curves from a paired experiment. *Biometrika*, 83(4), 835–848.

::: samesame.roc_curve_difference
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to compare `roc_curve_difference` with `auroc_difference`.
- Run [Compare models](../tutorials/compare-scorers.md).
- See [API: Testing](testing.md) for reproducibility settings.
