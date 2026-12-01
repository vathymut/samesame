# `MannWhitneyU`

Use `MannWhitneyU` for a two-sided permutation test of rank separation between two groups. Its statistic is the area under the receiver operating characteristic curve (AUROC): how often a `target` value ranks above a `source` value, with ties counting as half. It does not say whether anyone is worse off.

| | |
|---|---|
| Question | Does the `target`-versus-`source` rank probability differ from `0.5`? |
| Inputs | `source` reference values; `target` values under review |
| Run | Call `()`; optionally set permutation settings with `.set_permutation(...)` |
| `statistic` | AUROC, with `source` labeled 0 and `target` labeled 1 |
| `alternative` | `two-sided` |

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.056` and AUROC `0.94`. Target values usually rank higher in these eight observations; the result does not show that outcomes got worse.

## Null and statistic

The test labels `source` as 0 and `target` as 1. Its statistic is the empirical AUROC. It shuffles group labels while keeping values and any supplied weights fixed. An AUROC above `0.5` means target values tend to rank higher; below `0.5` means source values tend to rank higher.

The test checks rank separation, not every possible difference between distributions, and it does not test harm.

## Edge cases

- Ties use tie-group masses with 0.5 weight. No jitter is needed.
- `extra["null"]` is a read-only array of evaluated statistics. It can be shorter than the requested `n_permutations` when SciPy enumerates all possible arrangements.
- `extra["n_permutations"]` holds the requested count.
- The package does not implement `inference="asymptotic"`. The call raises `NotImplementedError`. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` for that null.

## Reference

::: samesame.MannWhitneyU
    options:
      show_root_heading: true
      heading_level: 3
