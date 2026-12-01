# API: Weighting

Overlap weighting restricts a sample comparison to common support. Use `.overlap()` when the groups partly overlap. Weighting tests whether the alarm survives on shared profiles.

## At a glance

| Entry | Role | Output |
|---|---|---|
| `MannWhitneyU(...).overlap()` / `Dsos(...).overlap()` | Convert calibrated `P(target\|x)` values into overlap weights | Weighted copy of the same test class with `.ess` |

`.overlap()` takes domain probabilities (`p_source`, `p_target`), not the tested scores. It returns a weighted copy of the same test class. Kish ESS equals `(sum w)^2 / sum w^2`, exposed as `.ess`.

1. Make holder with data.
2. Configure holder.
3. Call holder.
4. Read `pvalue`.

Configure weights with `.overlap()` and permutation settings with `.set_permutation()`. Each configuration returns a new holder and keeps the old holder unchanged. See [Report a result](../how-to/report-a-result.md) for the report fields and [API Testing](testing.md) for `batch`.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])
p_source = np.array([0.2, 0.3, 0.4, 0.5])
p_target = np.array([0.5, 0.6, 0.7, 0.8])

test = ss.Dsos(source, target)
test = test.overlap(p_source, p_target, shrinkage=0.5)
test = test.set_permutation(seed=np.random.default_rng(12345))
result = test()
print(test.ess)
print(result.pvalue, result.statistic)
```

Use `cross_val_predict` with `CalibratedClassifierCV` to estimate domain probabilities out of fold for real data. The arrays above stand in for those estimates. See [Weight for common support](../how-to/weight-for-common-support.md) for the full HELOC pattern.

## Formula

Let `p_source` and `p_target` hold the `P(target|x)` estimates. Let `n_s` and `n_t` hold the sample sizes. Clip probabilities to `[1e-6, 1 - 1e-6]`.

Define raw density ratios:

- `r_s = p_source / (1 - p_source) * n_s / n_t` for `source`.
- `r_t = (1 - p_target) / p_target * n_t / n_s` for `target`.

For `shrinkage` `s`, the unnormalized weight equals `1 / (s + (1 - s) / r)`. Normalize weights to mean one within each group.

- `0.0` gives the raw density ratio. Use it only with large overlap. It keeps full correction but raises variance.
- `0.5` gives symmetric overlap weights. Use it as the recommended setting. The signature default is `0.0`. It balances correction and precision.
- `1.0` gives uniform weights. Use it to recover the unweighted test.

Check `.ess` before you read the p-value. Stop when `ESS/n` falls below `0.1` or when one group collapses. A larger p-value with collapsed ESS signals lost precision. It does not signal reassurance.

Calibrate estimates under the target prior `n_t / (n_s + n_t)` from the array sizes. Adjust posterior odds first when calibration used another prior.

## Contracts and pitfalls

- **Start unweighted.** Add weights for a defined overlap question. Do not weight by default.
- **Keep domain probabilities out of sample or out of fold.** See [Common-support weighting](../explanation/common-support-weighting.md) for the estimation steps.
- **Separate roles.** Weights derive from domain probabilities. The tested score remains separate.
- **Gate on ESS.** Check `.ess` from the weighted test. Interpret each weighted p-value beside ESS. Report `ESS/n` with each weighted p-value.
- **Respect limits.** Weights do not create overlap absent from the data.

## Next steps

- Run [Weight for common support](../how-to/weight-for-common-support.md).
- Read [Common-support weighting](../explanation/common-support-weighting.md).
- Read [API Testing](testing.md).

--8<-- "snippets/abbreviations.txt"
