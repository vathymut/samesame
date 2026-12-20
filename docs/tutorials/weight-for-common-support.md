# Tutorial: Weight for common support

You take the case back. The new channel's applicants carry higher predicted risk. Two suspects stand in the room.

Suspect one: the applicants are riskier. Suspect two: the mix changed. More of the profiles now applying were always higher risk, and the model only reports that fact. The scores alone cannot separate the suspects.

So compare the groups on common ground. Some profiles exist in both groups. Some exist in only one. The profiles with no counterpart are ghosts: no weight can conjure a baseline twin for them. This tutorial builds weights for the profiles that do overlap. The [next tutorial](test-with-overlap-weights.md) then tests whether the high-risk score tail still differs on that common ground.

**Decision:** after adjusting for applicant mix, do the groups still overlap enough to compare scores?

Continue from [Monitor model scores](monitor-credit.md). That tutorial leaves in memory the split (`X_reference`, `X_candidate`, `bureau_col`) and the out-of-sample scores `reference_risk` and `candidate_risk`. The [next tutorial](test-with-overlap-weights.md) uses those scores. `reference` is the baseline group; `candidate` is the group under review.

--8<-- "snippets/dataset-script-note.txt"

## 1. Ask how much each applicant looks like the new channel

Give each applicant one number: `P(candidate|x)`, the estimated chance that a profile like this one comes from the new channel rather than the baseline. A classifier can supply it. Those chances then become the weights.

Guard the number. Two choices keep it honest.

- **Score out of fold.** Each probability must come from a model that did not see that applicant. A forest fitted and scored on the same rows separates the groups almost perfectly, so probabilities land near 0 or 1 and the weights react to noise. `cross_val_predict` fits on four folds and scores the held-out fifth.
- **Calibrate the output.** The weight formula uses the size of the probability, not just its order. A raw forest vote ranks profiles, but 0.8 need not mean that 80% of such profiles belong to `candidate`. `CalibratedClassifierCV` fits a sigmoid that maps the vote to a probability, so the odds mean what `OverlapWeights.from_probs` assumes.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain-model"
```

Estimate probabilities for two feature sets: all columns, and all columns except the bureau score. Build group labels once, 0 for `reference` and 1 for `candidate`, because both runs use the same applicants. Leave out `ExternalRiskEstimate`: it defined the split, so keeping it lets the classifier rediscover the split rather than describe overlap.

```python
import numpy as np

--8<-- "code/credit/common_support_heloc.py:heloc-domain-probabilities"
```

## 2. Turn those chances into weights

Give `OverlapWeights.from_probs` the two probability arrays for one feature set. It estimates how much more common each profile is in one group than in the other: profiles common to both groups gain weight, while profiles rare in one group lose it. The default `shrinkage=0.5` keeps the weights bounded, so no single profile can dominate the result the way an inverse-probability weight can.

```python
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-weights"
```

## 3. See what the weights leave

Weighting concentrates influence: a few applicants can carry much of their group's weight. Kish's effective sample size (`ESS`) turns that spread into an equivalent equally weighted count: `(sum w)^2 / sum(w^2)`. It is a summary of usable information, not a literal count of retained applicants.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-ess"
```

```text
All features: ESS candidate 22/2188, reference 2587/7683
Excluding the bureau score: ESS candidate 856/2188, reference 2990/7683
```

Now the twist. Look at the candidate column.

With every feature in place, the candidate effective sample size falls from 2,188 to 22. Only a few applicants resemble anyone in the baseline. Those few carry almost all the weight. The culprit hides in the feature list: the bureau score defined the split, so the classifier only rediscovers that split. It does not measure overlap.

Remove the bureau score and the picture changes. The effective size is 856, about 39% of the group. Enough applicants survive to support a test.

**What we learn:** the all-features weights leave almost no usable candidate sample, so they cannot answer the overlap question. The bureau-excluded weights keep a meaningful comparison group. Two weight sets are ready, `weights_all` and `weights_no_bureau`. Only one of them can go to trial.

**Next decision:** does the high-risk tail still differ once applicant mix is accounted for? Next, [put the weights to the test](test-with-overlap-weights.md). To follow default risk over months on book, see [Monitor a default CIF](monitor-default-cif.md).
