# `Venkatraman`

Use `Venkatraman` to compare two models' receiver operating characteristic (ROC) curves on the same cases. The test can find different trade-offs across cutoffs even when the models have the same AUROC. It has more power than an AUC comparison when the curves cross with similar areas.

| | |
|---|---|
| Question | Are the two ROC curves identical at every operating point? |
| Inputs | `labels` known outcomes; predictions from `candidate` and `reference` for the same cases |
| Run | `.permutation(seed=..., n_permutations=..., batch=...)` |
| `statistic` | Non-negative sum of the absolute differences in total errors across rank thresholds |
| `alternative` | `greater` |

```python
import numpy as np
import samesame as ss

labels = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.Venkatraman(labels, candidate, reference)
shape = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(f"{shape.pvalue:.3f} {shape.statistic:.1f}")
```

Expected output: p-value `0.250` and curve-gap statistic `4.0`. A small p-value suggests that the curves differ under the within-case exchangeability null.

## Null and statistic

The test holds the outcomes fixed and swaps the two predictions within each case. Its permutation null assumes that candidate and reference scores are exchangeable within each case. The test is sometimes called the Venkatraman–Begg test, after the paired procedure in Venkatraman and Begg (1996).

`statistic` is the non-negative sum of absolute gaps between the empirical ROC curves at rank thresholds; it is `0.0` for identical curves. At each threshold, the gap compares the total number of errors each score makes: cases ranked at or below the threshold plus controls ranked above it. The statistic sums the absolute differences over the thresholds. Larger gaps count as more extreme. pROC describes the method as an integrated absolute difference, but its paired code sums. Only the unpaired extension integrates.

## What this does not establish

A small p-value does not show which model has the better curve, where the curves differ, or which model has the higher AUROC. The test compares whole curves, not AUROC values; equal AUROC values do not imply identical curves. Use `DeLong` to compare AUROC values.

pROC returns no AUC estimate for this method on purpose, because the test is not an AUC comparison. The test also does not support partial AUC or smoothed ROC curves.

## Edge cases

- Tied predictions receive midranks (the average rank of the tied observations). The test does not add random jitter.
- The curve gap cannot be negative. The result reports `alternative="greater"` because larger gaps count as more extreme. This matches the `alternative` passed to SciPy.
- The statistic is a raw count on the rank-threshold scale. Values are not comparable across packages that normalize the gap differently.
- This test runs permutation inference only. No asymptotic mode is documented in the reference implementations.

## Also known as

- Venkatraman–Begg test (paired design)
- Venkatraman's test for two paired ROC curves
- `statistic = "VK"` in the R package `nsROC`

The unpaired extension is Venkatraman (2000). It is a different procedure; do not use that citation for this paired test.

## Other implementations

- R [`pROC::roc.test(..., method = "venkatraman")`](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html) documents the null as "the two curves are perfectly superposed" and returns the statistic `E`.
- R [`clinfun::roc.perm.test(marker, status, marker2 = ...)`](https://search.r-project.org/CRAN/refmans/clinfun/html/roc.perm.test.html) reports a normalized statistic.
- R [`nsROC::compareROCdep(..., statistic = "VK")`](https://cran.r-project.org/web/packages/nsROC/index.html) supports paired comparisons of more than two markers.
- No Python, Stata, or Julia implementation was found. Stata `roccomp` compares ROC areas, not whole curves.

## Reference

Venkatraman, E. S., and Begg, C. B. (1996). A distribution-free procedure for comparing receiver operating characteristic curves from a paired experiment. *Biometrika*, 83(4), 835–848.

::: samesame.Venkatraman
    options:
      show_root_heading: true
      heading_level: 3
      inherited_members: [statistic]

## Next steps

- See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to compare `Venkatraman` with `DeLong`.
- Run [Compare models](../tutorials/compare-scorers.md).
- See [Terminology](terminology.md) for the Venkatraman–Begg name and the paired ROC vocabulary.
- See [API: Testing](testing.md) for reproducibility settings.
