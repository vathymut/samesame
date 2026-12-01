# `DeLong`

Use `DeLong` to compare how well two models rank cases with a known outcome. It tests the difference between their AUROC values and can test whether the candidate model ranks better, worse, or differently in either direction.

| | |
|---|---|
| Question | Does the candidate model rank cases better or worse overall? |
| Inputs | `y_true` known outcomes; predictions from `candidate` and `reference` for the same cases |
| Run | Call with `(alternative)`; the default approximation needs no setup; permutation uses `.set_permutation(...)` |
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

Expected output: AUROC gap `0.22`, with candidate AUROC `1.0` and reference AUROC `0.78`. The candidate ranks cases better on this sample.

By default, `DeLong` uses a fast approximation based on the paired model results. To use a permutation test instead, set `inference="permutation"` and configure it with `.set_permutation(seed, n_permutations, batch)`.

The default calculation is deterministic and needs no seed. It stores `extra["auroc"]`, `extra["se"]`, and `extra["z"]`. If the estimated variation is zero, the test still returns a p-value: `1.0` for tied AUROCs, or `0.0` when the observed difference supports the requested direction.

## Choose a calculation method

1. Use the default approximation for routine ranking comparisons or when you need a fast, repeatable result.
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

- Tied values receive average ranks. No random jitter is added.
- Inputs are matched by position. Keep the labels and both prediction arrays in the same row order.
- Asymptotic `extra` holds per-model `"auroc"`, `"se"`, and `"z"`.
- Permutation `extra` holds read-only `"null"` with shape `(n_permutations,)`.
- Permutation `extra` holds `"n_permutations"` and per-model `"auroc"`.
- Select `alternative` for each call. Use `"greater"` when you want to test whether the candidate's AUROC is higher.

## Reference

::: samesame.DeLong
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
