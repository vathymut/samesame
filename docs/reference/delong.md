# `auroc_difference` (DeLong)

Two models scored the same cases. The outcomes are in. Now settle it: which model ranked the cases with the outcome better? `auroc_difference` is the rematch judge.

Use `auroc_difference` to compare two models on the same cases with known outcomes. The test is also known as DeLong's test for two correlated ROC curves. The statistic is `AUROC(candidate) - AUROC(reference)`. The null hypothesis is that the two AUROC values are equal, so the difference is zero.

The two curves are *correlated*, or *paired*: they come from two measurements on the same cases. Because the AUROCs rise and fall together on the same cases, the variance of their difference is not the sum of their variances. The test includes a covariance term. Ignoring the pairing can change the standard error and the p-value.

Choose the alternative before testing. It defaults to `"two-sided"`, which counts differences in either direction. `"greater"` counts positive differences as more extreme, and `"less"` counts negative differences. The permutation version instead assumes candidate and reference scores are exchangeable within each case.

| | |
|---|---|
| Question | Does the candidate model rank cases better or worse overall? |
| Inputs | `labels` known outcomes; predictions from `candidate` and `reference` for the same cases |
| Run | `auroc_difference(labels, candidate, reference, method=..., ...)` |
| `statistic` | `AUROC(candidate) - AUROC(reference)` |
| `test_id` | `auroc_difference` |
| `method` | `asymptotic` or `permutation` |
| `alternative` | `two-sided` (default), `greater`, or `less` |

```python
import numpy as np
import samesame as ss

labels = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

result = ss.auroc_difference(
    labels=labels,
    candidate=candidate,
    reference=reference,
    alternative="greater",
)
print(f"{result.pvalue:.4f} {result.statistic:.4f}")
```

Expected output: `0.1425 0.2222`. The positive statistic means the candidate ranks cases better on this sample.

## Null and statistic

`method="asymptotic"` uses a normal approximation for paired scores. `method="permutation"` swaps candidate and reference predictions within each case and assumes within-case exchangeability.

The asymptotic calculation estimates the AUROC difference and its variance from the scores' structural components and midranks, then uses a normal reference distribution for the p-value. The computation follows the Sun and Xu (2014) midrank algorithm. The result reports the AUROC difference, not the standard error or z-score.

For paired scores, the variance of the difference is:

$$
\operatorname{Var}(\hat\theta_c - \hat\theta_r)
= \operatorname{Var}(\hat\theta_c) + \operatorname{Var}(\hat\theta_r)
- 2\operatorname{Cov}(\hat\theta_c, \hat\theta_r).
$$

Here $\hat\theta_c$ and $\hat\theta_r$ are the candidate and reference AUROCs.

The covariance term is large when the two scores rank the cases in a similar way. Treating the AUROCs as independent drops that term, overstates the standard error, and changes the p-value.

The result reports the difference itself. pROC reports `Z` and a confidence interval for the difference. Stata `roccomp` reports a chi-square statistic. For a two-sided comparison, `Z` squared is a one-degree-of-freedom chi-square, so the numbers can agree even when the labels differ.

If the variance is zero, the normal approximation is undefined. With the default two-sided alternative, the result reports `p = 1.0` when the AUROCs are equal and `p = 0.0` when they differ. A one-sided alternative reports `p = 0.5` when they are equal, `p = 0.0` when the difference points in the tested direction, and `p = 1.0` when it points the other way. pROC reports the same boundary when both AUROCs are 1.

A positive difference means the candidate has the higher AUROC; a negative difference means the reference does.

## Choose a calculation method

Two judges can call the rematch. Use the asymptotic test for routine comparisons. Consider permutation for small samples or AUROCs near 0 or 1.

See [API: Testing](testing.md) for permutation settings and `batch`.

## Edge cases

- `labels` must contain both `0` and `1`; `labels`, `candidate`, and `reference` must be non-empty 1-D arrays of the same length.
- Tied values receive midranks (the average rank of the tied observations). No random jitter is added.
- Inputs are matched by position. Keep the labels and both prediction arrays in the same row order.
- The result reports the AUROC difference only. Compute each model's AUROC from its scores and the labels when you need the levels.

## Also known as

- DeLong's test for two correlated ROC curves
- DeLong–DeLong–Clarke-Pearson test
- Paired or correlated AUC comparison

The DeLong literature says *AUC* or *area under the ROC curve*. This package uses *AUROC* for the same quantity. The terms *c-statistic* and *concordance index* are translations, not the names used in the method's documentation.

## Other implementations

- R [`pROC::roc.test(..., method = "delong")`](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html) reports `Z`, a confidence interval for the difference, and documents the null as a difference in AUC. It compares two curves only.
- R [`precrec::auc_delong()`](https://evalclass.github.io/precrec/reference/auc_delong.html) and `auc_diff()` provide the covariance matrix and the paired comparison.
- Stata [`roccomp`](https://www.stata.com/manuals/rroccomp.pdf) tests `H0: area(mod1) = area(mod2)` with the DeLong covariance and reports a chi-square statistic. It can compare more than two areas and uses wide-form data for paired samples.
- Python [`MLstatkit.Delong_test`](https://pypi.org/project/MLstatkit/) and [`rocauc-comparison`](https://pypi.org/project/rocauc-comparison/) implement the same test with fewer result fields.
- No documented Julia implementation was found.

This package compares exactly two models and reports the AUROC difference.

## Reference

DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics*, 44(3), 837–845.

Sun, X., and Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 1389–1393.

::: samesame.auroc_difference
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to compare `auroc_difference` with `roc_curve_difference`.
- Run [Compare models](../tutorials/compare-scorers.md).
- See [API: Testing](testing.md) for reproducibility settings.
