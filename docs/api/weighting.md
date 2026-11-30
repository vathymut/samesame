# API: Weighting

Overlap weighting restricts a sample comparison to common support. Use `.overlap()` on `MannWhitneyU` or `Dsos` when `source` and `target` partly overlap.

## At a glance

| Entry | Role | Output |
|---|---|---|
| `MannWhitneyU(...).overlap()` / `Dsos(...).overlap()` | Convert calibrated `P(target\|x)` values into overlap weights | Weighted copy of the same test class with `.ess` |

`.overlap()` takes domain probabilities (`p_source`, `p_target`). It does not take the tested scores. It returns a weighted copy of the same test class. Kish ESS equals `(sum w)^2 / sum w^2`. The copy exposes ESS as `.ess`.

1. Make holder with data.
2. Configure holder.
3. Call holder.
4. Read `pvalue`.

Configuration uses `.overlap()` for weights. It uses `.set_permutation()` for permutation settings. Each configuration returns a new holder. It keeps the old holder unchanged.

```python
import numpy as np
import samesame as ss
from sklearn.model_selection import cross_val_predict

probs = cross_val_predict(clf, X, labels, cv=5, method="predict_proba")[:, 1]

test = ss.Dsos(source, target)
test = test.overlap(probs[labels == 0], probs[labels == 1])
test = test.set_permutation(seed=np.random.default_rng(12345))
result = test()
```

## Formula

Let `p_source` and `p_target` hold the `P(target|x)` estimates. Let `n_s` and `n_t` hold the sample sizes. Clip probabilities to `[1e-6, 1 - 1e-6]`.

Define raw density ratios:

- `r_s = p_source / (1 - p_source) * n_s / n_t` for `source`.
- `r_t = (1 - p_target) / p_target * n_t / n_s` for `target`.

For `shrinkage` `s`, the unnormalized weight equals `1 / (s + (1 - s) / r)`. `0.0` gives the raw density ratio. `0.5` gives symmetric overlap weights. `1.0` gives uniform weights. Normalize weights to mean one within each group.

Calibrate estimates under the target prior `n_t / (n_s + n_t)`. The prior follows from the array sizes. Adjust posterior odds first when calibration used another prior.

## Contracts and pitfalls

- **Start unweighted.** Add weights for a defined overlap question. Do not weight by default.
- **Keep domain probabilities out of sample or out of fold.** Exclude features that define the comparison. Estimate probabilities out of fold with a calibrated classifier.
  --8<-- "snippets/out-of-sample-warning.txt"
- **Separate roles.** Weights derive from domain probabilities. The tested score remains separate.
- **Gate on ESS.** Check `.ess` from the weighted test. Interpret each weighted p-value beside ESS. Report `ESS/n` with each weighted p-value. A larger p-value with collapsed ESS signals lost precision. It does not signal reassurance.
- **Respect limits.** Weights do not create overlap absent from the data.

## Next steps

- Run [Weight for common support](../examples/weight-for-common-support.md).
- Read [Common-support weighting](../explanation/common-support-weighting.md).
- Read [API Testing](testing.md).
