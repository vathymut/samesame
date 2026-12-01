# `MannWhitneyU`

Use `MannWhitneyU` for a two-sided permutation test of rank separation between two groups. It estimates the probabilistic index: the probability that a `target` value exceeds a `source` value, with ties counting as half. It can flag a rank difference, but it does not say whether anyone is worse off. Use a separate harm check for that question.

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

Expected output: p-value `0.056` and AUROC `0.94`. The empirical AUROC indicates that target values usually rank higher in these eight observations, while the permutation test gives limited evidence against the label-exchangeability null. Neither result shows that outcomes got worse.

## Null and statistic

The test labels the reference group as 0 and the group under review as 1. Its statistic is the empirical AUROC, equivalent to the Mann–Whitney rank statistic scaled to `[0, 1]`. It compares the observed AUROC with its permutation distribution, formed by permuting group labels while keeping values (and any supplied weights) fixed. The null hypothesis is exchangeability of group labels for the pooled values, equivalent to equal score distributions.

An AUROC above 0.5 means values from `target` tend to rank higher; below 0.5 means values from `source` tend to rank higher. The two-sided test checks whether the probabilistic index differs from 0.5. It detects rank separation, not every possible difference between distributions, and it does not test harm.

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

--8<-- "snippets/abbreviations.txt"
