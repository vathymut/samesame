# How to weight for common support

Use overlap weighting when you want to check whether a score difference remains among applicant profiles found in both groups. It gives these shared profiles more influence, but it cannot create overlap where none exists.

Reuse `X_source`, `X_target`, `source_risk`, and `target_risk` from [Monitor model scores](../tutorials/monitor-credit.md).

--8<-- "snippets/source-target.txt"

## 1. Estimate which group each applicant resembles

The domain classifier estimates each applicant's probability of belonging to `target`. This is not the risk score being tested. Estimate each probability out of fold, so the applicant was not used to fit the classifier that predicted it.

Fit and calibrate a classifier to distinguish the groups. Leave out `ExternalRiskEstimate`, which defined the split.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain"
```

Use the group probabilities to calculate weights, not as the scores being tested.

## 2. Build weights and check how much information remains

Pass the out-of-fold probabilities to `.overlap()` with `shrinkage=0.5`. Check the effective sample size (`ESS`) for each group before reading the p-value.

```python
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-weights"
```

```text
all features
Common-support: ESS source 2587/7683, target 22/2188

excluding split feature
Common-support: ESS source 2990/7683, target 856/2188
```

With all features, the target ESS is only 22 out of 2,188. Do not rely on that result: it has very low precision. Excluding the split feature retains 856 effective observations in the target group.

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

After excluding the split feature, the test still finds evidence that high-risk scores stand out in `target` among shared profiles (`p = 0.0001`). This compares score tails among overlapping profiles; it does not compare average risk or prove worse outcomes. See [API: Weighting](../reference/weighting.md) for the exact weighting behavior and ESS formula.
