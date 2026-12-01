# `Dsos`

`Dsos` tests movement into the high-score tail. Use it when higher scores mean more harm and the tail matters most.

| | |
|---|---|
| Question | Did `target` move into the harmful high-score tail? |
| Inputs | `source`, `target` |
| Run | `()`; set resampling with `.set_permutation(...)` |
| `statistic` | Tail-weighted AUC; it is not AUROC |
| `alternative` | `greater` |

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.Dsos(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
harm = test()
print(harm.pvalue, harm.statistic)
```

Expected output: p-value `0.028`. Higher scores mark more harm in this example.

Orient the score before you test: higher values must mean more harm. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for score examples.

## Null and statistic

1. Hold scores and weights fixed.
2. Shuffle group labels with `permutation_type="pairings"`.
3. Read one-sided tail-weighted AUC.

`statistic` lies in `[0, 1]`. It is not AUROC. Higher values mean more `target` mass in the low-FPR tail. The test targets the tail. It misses other shifts.

## Edge cases

- The curve keeps each distinct threshold with `drop_intermediate=False`.
- Ties need no jitter.
- `extra` holds read-only `"null"` with shape `(n_permutations,)`.
- `extra` holds `"n_permutations"`.
- The package does not implement `inference="asymptotic"`. The call raises `NotImplementedError`.

## Reference

::: samesame.Dsos
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
