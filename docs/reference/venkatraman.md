# `Venkatraman`

Shape test for two paired ROC curves. Use it when equal AUROC values can still hide a shape change. It catches what averages miss.

| | |
|---|---|
| Question | Do the paired ROC curves differ in shape? |
| Inputs | `y_true`, `candidate`, `reference` |
| Run | `()`; set resampling with `.set_permutation(...)` |
| `statistic` | Non-negative summed gap between paired ROC curves |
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

Expected output: a non-negative shape gap. Read a small p-value as curve difference, not higher AUROC.

## Null and statistic

1. Hold labels fixed.
2. Hold unordered score pairs fixed.
3. Swap candidate and reference within each observation with `permutation_type="samples"`.
4. Read two-sided shape gap.

`statistic` is non-negative and symmetric, `0.0` for identical models. The test checks curve equality. It does not test superiority. Do not read a small p-value as higher AUROC. Compare AUROC values with `DeLong`.

## Edge cases

- The test uses average midranks without jitter.
- The null gap is non-negative. The code passes `alternative="greater"` to `scipy` and reports `alternative="two-sided"`.
- `extra` holds read-only `"null"` with shape `(n_permutations,)`.
- `extra` holds `"n_permutations"` and per-model `"auroc"`.
- The package does not implement `Venkatraman(inference="asymptotic")`. The call raises `NotImplementedError`.

## Reference

::: samesame.Venkatraman
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
