# API: Weighting

Use overlap weighting when the groups have some feature profiles in common and you want to check whether a result remains among those comparable profiles. Overlap weights give less influence to profiles that are rare in the other group. They cannot create overlap where none exists.

`reference` is the baseline group; `candidate` is the group under review.

Build weights with `Weights.from_probabilities(p_candidate, p_reference)`, then pass them to `MannWhitneyU` or `Dsos` with `weights=`. The probabilities are group-membership probabilities (`p_candidate`, `p_reference`), not the scores being tested.

```python
import numpy as np
import samesame as ss

reference = np.array([0.10, 0.22, 0.28, 0.35])
candidate = np.array([0.30, 0.42, 0.55, 0.61])
p_candidate = np.array([0.5, 0.6, 0.7, 0.8])
p_reference = np.array([0.2, 0.3, 0.4, 0.5])

weights = ss.Weights.from_probabilities(p_candidate, p_reference, shrinkage=0.5)
print(weights.ess)

test = ss.Dsos(candidate, reference, weights=weights)
result = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(tuple(round(value, 2) for value in weights.ess))
print(f"{result.pvalue:.4f} {result.statistic:.4f}")
```

Expected output:

```text
(3.6296296296296293, 3.62962962962963)
(3.63, 3.63)
0.0578 0.2568
```

For real data, estimate group probabilities out of fold with `cross_val_predict` and `CalibratedClassifierCV`. See [Weight for common support](../how-to/weight-for-common-support.md) for an example.

The holder validates the `Weights` object at construction. Keep the object you passed and read `weights.ess` for Kish effective sizes as a `(candidate, reference)` tuple. `Weights` normalizes each group to mean one, so its arrays are always mean-normalized. An unweighted holder has no weights; its effective sizes are the group sizes. Check `weights.ess` before interpreting a weighted p-value. Pass `seed`, `n_permutations`, and `batch` to `.permutation()`. `DeLong.permutation()` also accepts `alternative`. See [API: Testing](testing.md) for `alternative` and `batch`.

--8<-- "snippets/overlap-pvalue-caveat.txt"

## Rules

- Pass `weights` to the constructor. There is no `.overlap()` method and no `sample_weight` argument. Build weights with `Weights.from_probabilities`.
- `weights` must be a `Weights` object. Tuples are not accepted.
- `Weights` validates both arrays at construction: 1-D, non-empty, finite, non-negative, and at least one positive value per group. It then normalizes each group to mean one. It is unhashable because it holds arrays.
- Probabilities must lie in `[0, 1]`. Values outside that range raise `ValueError`. Values within `eps` of a bound are clipped to `[eps, 1 - eps]` with a warning; provide calibrated values away from 0 and 1.
- `shrinkage` defaults to `0.5`. `eps` defaults to `1e-6`.
- `Weights.ess` reports Kish's effective sample size: `(sum w)^2 / sum(w^2)`. This summarizes weight concentration as an equivalent equally weighted sample size; it is not a literal number of retained observations.

## Formula

Let `p_candidate` and `p_reference` contain the calibrated `P(candidate|x)` values for each profile. Let `n_c` and `n_r` be the group sizes. After adjusting for the group-size prior, the odds give the estimated feature-density ratio between the groups. Values outside `[0, 1]` raise an error; values within `eps` of a bound are clipped with a warning.

The method first estimates how much more common each profile is in one group than the other:

- `r_r = p_reference / (1 - p_reference) * n_r / n_c` for `reference`.
- `r_c = (1 - p_candidate) / p_candidate * n_c / n_r` for `candidate`.

For `shrinkage` `s`, the unnormalized weight equals `1 / (s + (1 - s) / r)`. The method then scales the weights to have a mean of one within each group.

- `0.0` uses the full density ratio. It makes the strongest adjustment but can increase variability. Use it only when overlap is strong.
- `0.5` gives symmetric overlap weights, which emphasize the region of covariate overlap. This is the default and the recommended starting point because it balances adjustment and precision.
- `1.0` gives every observation equal weight, returning the unweighted test.

Check `weights.ess` before interpreting the p-value. Treat `ESS/n` below `0.1`, or a collapse in either group, as a warning that the result has low precision; this is a practical warning threshold, not a universal validity cutoff. A larger p-value after ESS collapses is not reassurance. Unpack the pair as `ess_candidate, ess_reference = weights.ess`, then divide each value by its group size for the fractions. Use `min(weights.ess)` and `max(weights.ess)` for a quick summary.

Calibrate probabilities using the candidate-group share implied by the array sizes, `n_c / (n_c + n_r)`. If calibration used a different group share, adjust the odds before calling `Weights.from_probabilities()`.

Use out-of-fold group probabilities and keep them separate from the scores being tested. Start unweighted; add weights for a defined overlap question. Weights cannot create overlap where none exists.

## Objects

::: samesame.Weights
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- Use the [how-to guide](../how-to/weight-for-common-support.md) for a real-data workflow.
- See [API: Testing](testing.md) for result fields and permutation settings.
