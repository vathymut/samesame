# `DeLong`

AUROC gap test for two models on shared labels. Use it to name the better model.

| | |
|---|---|
| Question | Is candidate AUROC different from reference AUROC? |
| Inputs | `y_true`, `candidate`, `reference` |
| Run | `(alternative)`; asymptotic needs no setup; permutation uses `.set_permutation(...)` |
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

Expected output: AUROC gap `0.22` with candidate `1.0` against reference `0.78`. Candidate AUROC exceeds reference AUROC.

`DeLong` uses asymptotic inference by default with the Sun and Xu covariance. The paired swap test uses `inference="permutation"`. It takes settings from `.set_permutation(seed, n_permutations, batch)`.

Asymptotic `DeLong` is deterministic and needs no `seed`. It stores `extra["auroc"]`, `extra["se"]`, and `extra["z"]`. A zero-variance comparison still returns a p-value. It returns `1.0` for tied AUROC values and `0.0` in the supported decisive direction.

## Choose inference

1. Use asymptotic for routine ranking comparison.
2. Use asymptotic when you need a fast deterministic p-value.
3. Use permutation for small samples or AUROC values near 0 or 1.
4. Use permutation when you must match the other swap nulls.

See [Report a result](../how-to/report-a-result.md) for `seed` and `n_permutations` and [API Testing](testing.md) for `batch`.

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

- Ranks use average midranks. Ties need no jitter.
- Order is positional. Keep labels fixed. Keep pairs aligned.
- Asymptotic `extra` holds per-model `"auroc"`, `"se"`, and `"z"`.
- Permutation `extra` holds read-only `"null"` with shape `(n_permutations,)`.
- Permutation `extra` holds `"n_permutations"` and per-model `"auroc"`.
- Select `alternative` before each call. Use `"greater"` when higher candidate AUROC warrants action.

## Reference

::: samesame.DeLong
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
