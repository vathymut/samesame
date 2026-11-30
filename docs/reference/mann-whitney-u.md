# `MannWhitneyU`

Shift screen for one score between two samples. Start here when you need a fast answer to one question: did the ranking move? It screens first; harm testing comes next.

| | |
|---|---|
| Question | Is target-over-source AUROC different from 0.5? |
| Inputs | `source`, `target` |
| Run | `()`; set resampling with `.set_permutation(...)` |
| `statistic` | AUROC with `source = 0` and `target = 1` |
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

Expected output: p-value `0.056` and AUROC `0.94`. The result supplies weak evidence of shift. It does not prove harm.

## Null and statistic

1. Hold scores fixed.
2. Shuffle group labels with `permutation_type="pairings"`.
3. Read two-sided AUROC.

`statistic` above 0.5 means `target` ranks higher. `statistic` below 0.5 means `source` ranks higher. The test detects rank-based shift. It does not detect each distribution change. It does not test harm.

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
