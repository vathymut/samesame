# How to weight for common support

**Task:** test whether target applicants retain a high-risk tail among profiles represented in both groups.
**You need:** out-of-sample risk scores and out-of-fold estimates of which group each person belongs to.
**Prerequisites:** run [Monitor model scores](../tutorials/monitor-credit.md) first.

`source` is the reference group; `target` is the group under review. The target group has a higher sample mean predicted risk: 73% versus 44%. But the groups also differ in their applicant profiles. Overlap weighting gives more influence to profiles represented in both groups. The one-sided `Dsos` test then asks whether the higher-risk tail remains more pronounced in `target`.

Reuse `X_source`, `X_target`, `source_risk`, and `target_risk` from [Monitor model scores](../tutorials/monitor-credit.md).

## 1. Estimate which group each applicant resembles

The domain classifier estimates each applicant's group-membership probability, `P(target | features)`. This is not the risk score being tested. Estimate the probability out of fold: each applicant must be left out when the classifier predicts their group.

1. Fit a classifier to distinguish the two groups.
2. Calibrate its probabilities with `CalibratedClassifierCV` and `cross_val_predict`.
3. Fit once with all 23 features and once without `ExternalRiskEstimate`, which defined the split.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain"
```

| Setup | Domain AUROC | Mean `source` probability | Mean `target` probability |
|---|---|---:|---:|
| All features | 1.000 | 0.001 | 0.996 |
| Without split feature | 0.951 | 0.094 | 0.673 |

Domain AUROC measures how well the classifier separates the groups using their features. Here, values near 1 show that the classifier can distinguish the groups well—a sign that covariate overlap may be limited. They do not measure the risk model's accuracy.

Use these group probabilities to calculate weights, not as the values being tested. Keep the risk scores separate. Leave out any feature that directly defines the split.

## 2. Build weights and check how much information remains

1. Pass out-of-fold probabilities to `.overlap()` with `shrinkage=0.5`.
2. Check `.ess` before reading a p-value. ESS estimates how many equally weighted applicants would provide similar precision.
3. Report ESS relative to the original sample size (`ESS/n`).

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

With all features, the target ESS is only 22 out of 2,188. That weighted result has very low precision, so do not rely on its p-value. Excluding the feature used to form the groups retains 856 effective observations in the target group.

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

After excluding the split feature, the weighted `Dsos` test gives evidence against the label-exchangeability null in the harmful direction (`p = 0.0001`). This indicates that higher risk scores remain more prominent in the weighted overlap region. It is not a test of a mean-risk difference or proof that outcomes are worse.

## Interpret the result

A useful weighted result needs enough information in both groups. Low ESS means lower precision, not reassurance. Choose an ESS threshold before interpreting results; see [API: Weighting](../reference/weighting.md) for the weighting details.

**Recap:** overlap weighting emphasizes comparable profiles; `Dsos` tests for greater separation in the harmful tail. Check ESS first, and keep the risk scores separate from the probabilities used to create the weights.

## Next steps

1. Read [Common-support weighting](../explanation/common-support-weighting.md) for the idea behind the method.

--8<-- "snippets/abbreviations.txt"
