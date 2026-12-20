# API: Weighting

Some applicants have no twin in the other group. Give the profiles that exist in both groups most of the weight. Let the overlap weights quietly turn down the volume on everyone else.

Use overlap weighting when the groups have some feature profiles in common and you want to check whether a result remains among those comparable profiles. Overlap weights give less influence to profiles that are rare in the other group. They cannot create overlap where none exists.

The method implements the overlap weights of Li, Morgan, and Zaslavsky (2018) at its default `shrinkage=0.5`. The `shrinkage` option blends toward equal weights.

`reference` is the baseline group; `candidate` is the group under review.

Build weights with `OverlapWeights.from_probs(p_candidate, p_reference)`, then pass them to `rank_shift` or `adverse_shift` with `overlap_weights=`. The probabilities are group-membership probabilities `P(candidate | x)`: `p_candidate` for the `candidate` rows and `p_reference` for the `reference` rows, not the scores being tested.

```python
import numpy as np
import samesame as ss

reference = np.array([0.10, 0.22, 0.28, 0.35])
candidate = np.array([0.30, 0.42, 0.55, 0.61])
p_candidate = np.array([0.5, 0.6, 0.7, 0.8])
p_reference = np.array([0.2, 0.3, 0.4, 0.5])

weights = ss.OverlapWeights.from_probs(p_candidate, p_reference, shrinkage=0.5)

result = ss.adverse_shift(
    candidate,
    reference,
    overlap_weights=weights,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(tuple(round(value, 2) for value in weights.ess))
print(f"{result.pvalue:.4f} {result.statistic:.4f}")
```

Expected output:

```text
(3.63, 3.63)
0.0578 0.2568
```

For real data, estimate group probabilities out of fold with `cross_val_predict` and `CalibratedClassifierCV`. See [Weight for common support](../tutorials/weight-for-common-support.md) for an example.

Each two-sample function validates the `OverlapWeights` object. Keep the object you passed and read `weights.ess` for Kish effective sizes as a `(candidate, reference)` tuple. Unpack them with `candidate_ess, reference_ess = weights.ess`. The `OverlapWeights(candidate, reference)` constructor and `OverlapWeights.from_probs` both normalize each group to mean one. Without `overlap_weights`, the effective sizes are the group sizes. Check `weights.ess` before interpreting a weighted p-value.

Pass `seed`, `n_permutations`, and `batch` to the function, plus `alternative` on directional tests. See [API: Testing](testing.md) for `alternative` and `batch`.

--8<-- "snippets/overlap-pvalue-caveat.txt"

## Rules

- Pass `overlap_weights=` to the function. There is no `sample_weight` argument. Build weights with `OverlapWeights.from_probs` or `OverlapWeights(...)`; both normalize each group to mean one.
- `overlap_weights` must be an `OverlapWeights` object. Tuples are not accepted.
- `OverlapWeights` validates both arrays at construction: 1-D, non-empty, finite, non-negative, and at least one positive value per group. It mean-normalizes the arrays. `OverlapWeights` is unhashable because it holds arrays.
- `OverlapWeights.candidate` must match the `candidate` sample length, and `OverlapWeights.reference` must match the `reference` sample length. A mismatch raises `ValueError`.
- `OverlapWeights.ess` reports a `(candidate, reference)` tuple with Kish's effective sample size: `(sum w)^2 / sum(w^2)`. This summarizes weight concentration as an equivalent equally weighted sample size; it is not a literal number of retained observations.
- Probabilities must lie in `[0, 1]`. Values outside that range raise `ValueError`. Values within `eps` of a bound are clipped to `[eps, 1 - eps]` with a warning; provide calibrated values away from 0 and 1.
- `shrinkage` lies in `[0, 1]` and defaults to `0.5`. `eps` lies in `(0, 0.5)` and defaults to `1e-6`.

## Formula

Let `p_candidate` and `p_reference` contain the calibrated `P(candidate|x)` values for each profile. Let `n_c` and `n_r` be the group sizes. After adjusting for the group-size prior, the odds give the estimated feature-density ratio between the groups.

The method first estimates how much more common each profile is in one group than the other:

- `r_r = p_reference / (1 - p_reference) * n_r / n_c` for `reference`.
- `r_c = (1 - p_candidate) / p_candidate * n_c / n_r` for `candidate`.

For `shrinkage` `s`, the unnormalized weight equals `1 / (s + (1 - s) / r)`. The method then scales the weights to have a mean of one within each group.

| `shrinkage` | Weight | Use |
|---|---|---|
| `0.0` | Full density ratio | Strongest adjustment, but can increase variability. Use it only when overlap is strong. |
| `0.5` | Overlap weights | Default. Balances adjustment and precision. |
| `1.0` | Equal weights | Reproduces the unweighted test. |

At the default `shrinkage=0.5`, overlap weights are bounded, unlike inverse-probability weights, so a profile with a probability near 0 or 1 does not dominate the result. The formula is bounded for any `shrinkage > 0`; only `shrinkage=0.0` gives the unbounded full density ratio.

Check `weights.ess` before interpreting the p-value. Treat `ESS/n` below `0.1`, or a collapse in either group, as a warning that the result has low precision; this is a practical warning threshold, not a universal validity cutoff.

Unpack the pair as `ess_candidate, ess_reference = weights.ess`, then divide each value by its group size for the fractions. Use `min(weights.ess)` and `max(weights.ess)` for a quick summary.

Calibrate probabilities using the candidate-group share implied by the array sizes, `n_c / (n_c + n_r)`. If calibration used a different group share, adjust the odds before calling `OverlapWeights.from_probs()`.

Use out-of-fold group probabilities and keep them separate from the scores being tested. Start unweighted; add weights for a defined overlap question. Overlap weights cannot create overlap where none exists.

## When not to use weights

Know when to walk away from the comparison. Overlap weights have hard limits:

- The groups have no shared profiles. Overlap weights cannot make a comparison valid where the data have no common support.
- The probabilities are in-sample or uncalibrated. Estimation error and overfitting can distort the weights.
- You need a population-average result. Overlap weights target the overlap population, not the full population.

## References

- Li, F., Morgan, K. L., and Zaslavsky, A. M. (2018). Balancing covariates via propensity score weighting. *Journal of the American Statistical Association*, 113(521), 390–400.
- Rosenbaum, P. R., and Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika*, 70(1), 41–55.

## Objects

::: samesame.OverlapWeights
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- Use the [weighting tutorial](../tutorials/weight-for-common-support.md) for a real-data workflow.
- Run the tests with [Test with overlap weights](../tutorials/test-with-overlap-weights.md).
- See [API: Testing](testing.md) for result fields and permutation settings.
