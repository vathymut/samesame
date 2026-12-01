# `MannWhitneyU`

Use `MannWhitneyU` to check whether values in two groups tend to rank differently. It can flag a change in ordering, but it does not say whether anyone is worse off. Use a separate harm check for that question.

| | |
|---|---|
| Question | Do values in one group tend to rank higher than values in the other? |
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

Expected output: p-value `0.056` and AUROC `0.94`. The groups' values tend to rank differently, but this is weak evidence of a difference. It does not show harm.

## Null and statistic

The test labels the reference group as 0 and the group under review as 1. It compares the observed AUROC with AUROCs from repeatedly rearranging the group labels while keeping the values fixed.

An AUROC above 0.5 means values from `target` tend to rank higher; below 0.5 means values from `source` tend to rank higher. The test checks whether AUROC differs from 0.5. It detects changes in ranking, not every possible change in the data, and it does not test harm.

## Edge cases

- Ties use tie-group masses with 0.5 weight. No jitter is needed.
- `extra` holds read-only `"null"` with shape `(n_permutations,)`.
- `extra` holds `"n_permutations"`.
- The package does not implement `inference="asymptotic"`. The call raises `NotImplementedError`. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` for that null.

## Reference

::: samesame.MannWhitneyU
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
