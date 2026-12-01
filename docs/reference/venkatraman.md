# `Venkatraman`

Use `Venkatraman` to compare two models' receiver operating characteristic (ROC) curves on the same cases. It can find different trade-offs across cutoffs even when the models have the same AUROC.

| | |
|---|---|
| Question | Do the models make different trade-offs across cutoffs? |
| Inputs | `y_true` known outcomes; predictions from `candidate` and `reference` for the same cases |
| Run | Call `()`; optionally set permutation settings with `.set_permutation(...)` |
| `statistic` | Non-negative sum of the gaps between the two curves |
| `alternative` | `two-sided` |

```python
import numpy as np
import samesame as ss

y_true = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.Venkatraman(y_true, candidate, reference)
test = test.set_permutation(seed=np.random.default_rng(12345))
shape = test()
print(shape.pvalue, shape.statistic)
print(shape.extra["auroc"])
```

Expected output: a non-negative curve gap. A small p-value suggests that the curves differ; it does not show that one model has a higher AUROC.

## Null and statistic

The test holds the outcomes fixed and swaps the two predictions within each case.

`statistic` is the non-negative sum of absolute gaps between the empirical ROC curves at rank thresholds; it is `0.0` for identical curves. The two-sided test asks whether the curves differ; it does not say which model is better. Use `DeLong` to compare AUROC values.

## Edge cases

- Tied predictions receive midranks (the average rank of the tied observations). The test does not add random jitter.
- The curve gap cannot be negative. The result reports `alternative="two-sided"` because a difference in either direction matters.
- `extra["null"]` is a read-only array of evaluated statistics. It can be shorter than the requested `n_permutations` when SciPy enumerates all possible arrangements.
- `extra["n_permutations"]` holds the requested count; `extra["auroc"]` holds each model's AUROC.
- The package does not implement `Venkatraman(inference="asymptotic")`. The call raises `NotImplementedError`.

## Reference

::: samesame.Venkatraman
    options:
      show_root_heading: true
      heading_level: 3
