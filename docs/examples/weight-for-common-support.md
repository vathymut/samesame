# How to weight for common support

**Task:** test whether a harm alarm persists on shared profiles.
**You need:** out-of-sample risk scores plus out-of-fold domain probabilities.
**Prerequisites:** run [Monitor model scores](../get-started/monitor-credit.md) first. Read [Before you test](../get-started/before-you-test.md) for out-of-sample inputs.

The example reuses the HELOC setup from [Monitor model scores](../get-started/monitor-credit.md). Unweighted risk rises from 44% in `source` to 73% in `target`. The weighted test shows whether comparable applicants also score higher.

## 1. Estimate domain probabilities out of fold

1. Fit a domain classifier for `P(target|x)`.
2. Calibrate the classifier with `CalibratedClassifierCV`.
3. Return probabilities with `cross_val_predict`.
4. Fit once with all 23 features.
5. Fit once without `ExternalRiskEstimate`.

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-domain"
```

| Setup | Domain AUROC | Mean `source` probability | Mean `target` probability |
|---|---|---:|---:|
| All features | 1.000 | 0.001 | 0.996 |
| Without split feature | 0.951 | 0.094 | 0.673 |

The classifier reproduces the split rule with all features. The groups are disjoint by construction. The setup without the split feature retains overlap.

1. Use domain probabilities only for weights.
2. Keep risk scores as the tested score.
3. Exclude split-defining features.

## 2. Build weights and check ESS first

1. Pass out-of-fold probabilities to `.overlap()`.
2. Use `shrinkage=0.5` for stable weights.
3. Read `.ess` before you read any p-value.
4. Report `ESS/n` with each result.

Risk scores come from [Monitor model scores](../get-started/monitor-credit.md). Run that tutorial first.

```python
import samesame as ss

--8<-- "examples/credit/common_support_heloc.py:heloc-weights"
```

```text
all features
Common-support: ESS source 2587/7683, target 22/2188

excluding split feature
Common-support: ESS source 2990/7683, target 856/2188
```

`target` ESS collapses to 22 with all features. The weighted test loses precision. ESS reaches 856 without the split feature.

A larger p-value with collapsed ESS follows the ESS gate in [API Weighting](../api/weighting.md).

## 3. Test whether the alarm persists

Follow the four holder steps in [Before you test](../get-started/before-you-test.md). Configuration sets the seed on each holder.

```python
import numpy as np
import samesame as ss

--8<-- "examples/credit/common_support_heloc.py:heloc-test"
```

```text
Unweighted p-value: 0.0001

all features
Common-support: p-value 0.0020

excluding split feature
Common-support: p-value 0.0001
```

The alarm persists without the split feature. Comparable applicants on 22 features also score higher. The all-features result loses precision through ESS collapse.

## Expected outcome and troubleshooting

- **Healthy ESS and small p-value:** the signal persists on comparable observations.
- **Healthy ESS and large p-value:** non-overlap drives the unweighted alarm.
- **Collapsed ESS and larger p-value:** the test loses precision. Do not read it as reassurance. Report `ESS/n` with each weighted p-value. See the ESS gate in [API Weighting](../api/weighting.md).

**Recap:** you gated on ESS before you read p-values. The weighted alarm persists on overlap.

## Next steps

1. Read [Common-support weighting](../explanation/common-support-weighting.md).
2. Read [API Weighting](../api/weighting.md).
3. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
