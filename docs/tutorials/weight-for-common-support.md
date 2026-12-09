# Tutorial: Weight for common support

The new channel's applicants get higher predicted risk. That could mean they are riskier, or it could mean the mix of people has changed. This tutorial builds weights that compare the two groups on common ground. The [next one](test-with-overlap-weights.md) puts those weights to work.

[Monitor model scores](monitor-credit.md) leaves the split in memory: `X_reference`, `X_candidate`, and `bureau_col`. It also leaves the out-of-sample risk scores, `reference_risk` and `candidate_risk`, which the [next tutorial](test-with-overlap-weights.md) uses. Recall that `reference` is the baseline group and `candidate` is the group under review.

## 1. Ask how much each applicant looks like the new channel

You need one number per applicant: `P(candidate|x)`, the chance that a profile like this one comes from the new channel rather than the baseline. A classifier can supply it. Those chances then become the weights.

Two choices keep the number honest.

- **Score out of fold.** Each probability must come from a model that did not see that applicant. A forest fitted and scored on the same rows separates the groups almost perfectly, so probabilities land near 0 or 1 and the weights react to noise. `cross_val_predict` fits the classifier on four folds and scores the fifth.
- **Calibrate the output.** The weight formula uses the size of the probability, not just its order. A raw forest vote ranks profiles, but 0.8 need not mean that 80% of such profiles belong to `candidate`. `CalibratedClassifierCV` fits a sigmoid that maps the vote to a probability, so the odds mean what `Overlap.from_probs` assumes.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain-model"
```

You will score two feature sets: every column, and every column except the bureau score. Build the group labels once, 0 for `reference` and 1 for `candidate`, because both runs use the same applicants. Leave out `ExternalRiskEstimate`: it defined the split, so keeping it lets the classifier rediscover the split, and the weights then describe the split itself.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain-probabilities"
```

## 2. Turn those chances into weights

Give `Overlap.from_probs` the two arrays for one feature set. It estimates how much more common each profile is in one group than in the other: profiles common to both groups gain weight, profiles rare in one group lose it.

The default `shrinkage=0.5` keeps the weights bounded. No single profile can dominate the result the way an inverse-probability weight can.

```python
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-weights"
```

## 3. See what the weights leave

Weighting concentrates influence: a few applicants can carry much of their group's weight. Kish's effective sample size (`ESS`) turns that spread into an equivalent equally weighted count: `(sum w)^2 / sum(w^2)`.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-ess"
```

```text
All features: ESS candidate 22/2188, reference 2587/7683
Excluding the bureau score: ESS candidate 856/2188, reference 2990/7683
```

Look at the candidate column. With every feature in place, the candidate effective sample size falls from 2,188 to 22: only a few resemble anyone in the baseline, so those few carry almost all the weight. Without the bureau score, the effective size is 856, about 39% of the group, enough to support a test.

Two weight sets are ready, `weights_all` and `weights_no_bureau`. Next, [put them to the test](test-with-overlap-weights.md).
