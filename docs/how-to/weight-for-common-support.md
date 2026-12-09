# How to weight for common support

Use overlap weighting when you want to check whether a score difference remains among applicant profiles found in both groups. It gives these shared profiles more influence, but it cannot create overlap where none exists.

Reuse `X_reference`, `X_candidate`, `reference_risk`, and `candidate_risk` from [Monitor model scores](../tutorials/monitor-credit.md).

--8<-- "snippets/reference-candidate.txt"

## 1. Estimate which group each applicant resembles

The domain classifier estimates each applicant's probability of belonging to `candidate`. This is not the risk score being tested. Estimate each probability out of fold, so the applicant was not used to fit the classifier that predicted it.

Fit and calibrate a classifier to distinguish the groups. Leave out `ExternalRiskEstimate`, which defined the split.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain"
```

## 2. Build weights and check how much information remains

Pass the out-of-fold probabilities to `Weights.from_probabilities()` and pass the result to the test with `weights=`. Check the effective sample size (`ESS`) for each group before reading the p-value.

--8<-- "snippets/overlap-pvalue-caveat.txt"

```python
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-weights"
```

```text
all features
Common-support: ESS candidate 22/2188, reference 2587/7683

excluding split feature
Common-support: ESS candidate 856/2188, reference 2990/7683
```

With all features, the candidate ESS is only 22 out of 2,188. Do not rely on that result: it has very low precision. Excluding the split feature retains 856 effective observations in the candidate group.

## 3. Test for the higher-risk tail after weighting

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-test"
```

```text
Unweighted p-value: 0.0001

all features
Common-support: p-value 0.0020

excluding split feature
Common-support: p-value 0.0001
```

After excluding the split feature, the example reports evidence that high-risk scores stand out in `candidate` among shared profiles (`p = 0.0001`). This compares score tails among overlapping profiles; it does not compare average risk or prove worse outcomes. See [API: Weighting](../reference/weighting.md) for the weighting behavior, ESS formula, and p-value caveat.
