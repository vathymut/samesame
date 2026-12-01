# `Dsos`

Use `Dsos` when you have a measure linked to harm and want to check whether the group under review has moved into its high-value range. Higher values must mean more harm.

| | |
|---|---|
| Question | Did `target` move into the high-value range you defined as harmful? |
| Inputs | `source` reference values; `target` values under review |
| Run | Call `()`; optionally set permutation settings with `.set_permutation(...)` |
| `statistic` | Tail-weighted AUC; this is not AUROC |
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

Expected output: p-value `0.028`. In this example, higher scores represent more harm.

Choose the direction before testing: higher values must mean more harm. If lower values mean worse outcomes, reverse the sign. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for examples.

## Null and statistic

The test compares the observed tail-weighted AUC with values from repeatedly rearranging the group labels while keeping scores and weights fixed. It checks for movement in the harmful direction.

`statistic` is between 0 and 1. It is not AUROC. Higher values mean more of `target` falls into the high-value range while fewer reference cases do. Because the test focuses on the tail, it may miss other kinds of change.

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
