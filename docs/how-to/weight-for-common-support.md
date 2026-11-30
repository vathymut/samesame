# How to weight for common support

**Task:** test whether a harm alarm persists on shared profiles.
**You need:** out-of-sample risk scores plus out-of-fold domain probabilities.
**Prerequisites:** run [Monitor model scores](../tutorials/monitor-credit.md) first.

Unweighted risk rises from 44% in `source` to 73% in `target`. That gap mixes risk with composition. The weighted test asks the sharper question: do comparable applicants also score higher?

You reuse `X_source`, `X_target`, `source_risk`, and `target_risk` from [Monitor model scores](../tutorials/monitor-credit.md).

## 1. Estimate domain probabilities out of fold

1. Fit a domain classifier for `P(target|x)`.
2. Calibrate with `CalibratedClassifierCV` and `cross_val_predict`.
3. Fit once with all 23 features and once without `ExternalRiskEstimate`.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-domain"
```

| Setup | Domain AUROC | Mean `source` probability | Mean `target` probability |
|---|---|---:|---:|
| All features | 1.000 | 0.001 | 0.996 |
| Without split feature | 0.951 | 0.094 | 0.673 |

Use probabilities only for weights. Keep risk scores as the tested score. Leave out any feature that defines the split.

## 2. Build weights and check ESS first

1. Pass out-of-fold probabilities to `.overlap()` with `shrinkage=0.5`.
2. Read `.ess` before you read any p-value.
3. Report `ESS/n` with each result.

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

## 3. Test whether the alarm persists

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

The alarm persists without the split feature. Shared profiles still score higher. Composition alone does not explain the gap.

## Expected outcome and troubleshooting

A clean run keeps ESS healthy and tests the same alarm on overlap. Low ESS means low precision, not reassurance. See the ESS gate in [API Weighting](../reference/weighting.md).

**Recap:** you gated on ESS before you read p-values. You kept composition out of the verdict. The alarm must earn its keep on overlap.

## Next steps

1. Read [Common-support weighting](../explanation/common-support-weighting.md).
2. Read [API Weighting](../reference/weighting.md).

--8<-- "snippets/abbreviations.txt"
