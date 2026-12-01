# `DeLong`

Use `DeLong` to compare two models' AUROC values on the same cases with known outcomes. `alternative="greater"` tests whether the candidate AUROC is higher; `"less"` tests whether it is lower; `"two-sided"` tests for a difference in either direction.

| | |
|---|---|
| Question | Does the candidate model rank cases better or worse overall? |
| Inputs | `y_true` known outcomes; predictions from `candidate` and `reference` for the same cases |
| Run | Call with `(alternative)`; the default asymptotic test needs no setup; permutation uses `.set_permutation(...)` |
| `statistic` | `AUROC(candidate) - AUROC(reference)` |
| `alternative` | Caller selects `two-sided`, `greater`, or `less` |

```python
import numpy as np
import samesame as ss

y_true = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.DeLong(y_true, candidate, reference)
result = test(alternative="greater")
print(result.pvalue, result.statistic)
print(result.extra["auroc"])
```

Expected output: AUROC gap `0.22`, with candidate AUROC `1.0` and reference AUROC `0.78`. The candidate has higher rank discrimination on this sample.

By default, `DeLong` uses DeLong's asymptotic normal test: a large-sample normal approximation with a covariance estimate that accounts for the paired predictions. Its null hypothesis is equal AUROCs. To use a permutation test instead, set `inference="permutation"` and configure it with `.set_permutation(seed, n_permutations, batch)`. That method swaps candidate and reference predictions within each case; its null is within-case exchangeability (the two model labels are interchangeable within each pair).

The default calculation is deterministic and needs no seed. It stores `extra["auroc"]`, `extra["se"]`, and `extra["z"]`. Here, `se` is the estimated standard error of the AUROC difference and `z` is that difference divided by its standard error. If the estimated variance is zero, the test still returns a p-value: `1.0` for tied AUROCs, or `0.0` when the observed difference supports the requested direction.

## Choose a calculation method

1. Use the default asymptotic normal test for routine ranking comparisons or when you need a fast, repeatable result.
2. Consider permutation for small samples or AUROCs near 0 or 1.
3. Use permutation when you need the same kind of comparison as the other paired tests.

See [Report a result](../how-to/report-a-result.md) for which settings to record and [API: Testing](testing.md) for `batch`.

```python
import numpy as np
import samesame as ss

y_true = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.DeLong(y_true, candidate, reference, inference="permutation")
test = test.set_permutation(seed=np.random.default_rng(12345))
result = test(alternative="greater")
print(result.pvalue, result.statistic)
```

## Edge cases

- Tied values receive midranks (the average rank of the tied observations). No random jitter is added.
- Inputs are matched by position. Keep the labels and both prediction arrays in the same row order.
- Asymptotic `extra` holds per-model `"auroc"`, `"se"`, and `"z"`.
- Permutation `extra["null"]` is a read-only array of evaluated statistics. It can be shorter than the requested `n_permutations` when SciPy enumerates all possible arrangements.
- Permutation `extra["n_permutations"]` holds the requested count; `extra["auroc"]` holds each model's AUROC.
- Select `alternative` for each call. Use `"greater"` when you want to test whether the candidate's AUROC is higher.

## Reference

::: samesame.DeLong
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
