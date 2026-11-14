# Weight for common support

[Monitor a credit model](monitor-credit.md) found predicted risk rising from
about 44% in `source` to 73% in `target` (harm p-value `0.0001`). That
unweighted
test counts every application equally. A skeptic asks: *is the alarm driven
only by extreme `target` applications with no counterparts in `source`, or do
comparable applicants score higher too?*
[Common-support weighting](../../explanation/common-support-weighting.md)
answers exactly that. This example runs it on the same HELOC data.

The standalone script is
[`common_support_heloc.py`](https://github.com/vathymut/samesame/blob/main/docs/examples/credit/common_support_heloc.py).

## Prerequisites

Complete [Monitor a credit model](monitor-credit.md) first — same split,
source-trained risk model, and out-of-sample `source_risk` and `target_risk`
scores. You also need the feature matrices `X_source` and `X_target`,
`import numpy as np`, and `import samesame as ss`.

## 1. Estimate domain probabilities

Fit a domain classifier to estimate each application's `P(target|x)` —
calibrated with `CalibratedClassifierCV` and returned out of fold by
`cross_val_predict`, so each row's probability comes from folds that exclude
it. Compare two fits: one on all 23 features, one on the remaining 22 after
dropping the split feature:

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-domain"
```

```python
from sklearn.metrics import roc_auc_score

for label, domain_prob in domain_probabilities.items():
    source_prob = domain_prob[labels == 0]
    target_prob = domain_prob[labels == 1]
    print(label)
    print(f"  Domain AUC: {roc_auc_score(labels, domain_prob):.3f}")
    print(f"  Mean source probability: {source_prob.mean():.3f}")
    print(f"  Mean target probability: {target_prob.mean():.3f}")
```

=== "All features"

    | Metric | Value |
    |---|---:|
    | Domain AUC | 1.000 |
    | Mean `source` probability | 0.001 |
    | Mean `target` probability | 0.996 |

    The classifier recovers the split rule. The split feature pins the groups
    to disjoint supports — weighting on these probabilities would compare
    regions where no overlap exists.

=== "Excluding split feature"

    | Metric | Value |
    |---|---:|
    | Domain AUC | 0.951 |
    | Mean `source` probability | 0.094 |
    | Mean `target` probability | 0.673 |

    Discrimination stays strong, but the probability distributions now share
    support — the useful question: how much do the groups overlap on the
    features that do not define the split?

Keep `domain_probabilities` separate from `source_risk` and `target_risk`:
they build the weights, while predicted risk remains the tested score. See
[Common-support weighting](../../explanation/common-support-weighting.md)
for why the split feature must stay out and how the target prior is handled.

## 2. Gate on effective sample size

Never read a weighted p-value without checking [`ess`][samesame.ess], Kish's
effective sample size (ESS), first.
Pass the out-of-fold domain probabilities to
[`domain_weights`][samesame.domain_weights] with `shrinkage=0.5` under all
three `reweight` modes (see the [Weighting API](../../api/weighting.md)):

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-weights"
```

Expected output:

```text
all features
Source-weighted: ESS source 2587/7683, target 2188/2188
Target-weighted: ESS source 7683/7683, target 22/2188
Common-support: ESS source 2587/7683, target 22/2188

excluding split feature
Source-weighted: ESS source 2990/7683, target 2188/2188
Target-weighted: ESS source 7683/7683, target 856/2188
Common-support: ESS source 2990/7683, target 856/2188
```

- **All features:** `target` ESS collapses to `22/2,188` under
  target-weighted and common-support weighting — the weights concentrate on
  the handful of most `source`-like `target` applications, those nearest the
  `ExternalRiskEstimate = 63` cutoff, leaving the reweighted sample worth
  about 22 observations out of 2,188.
- **Excluding split feature:** `target` ESS recovers to `856/2,188` against
  `2,990/7,683` in `source`. Hundreds of applications sit in common support
  across the other 22 features.

## 3. Test whether the alarm survives

Pass the stored weights to [`harm_pvalue`][samesame.harm_pvalue] and compare
against the unweighted baseline:

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-test"
```

Expected output:

```text
Unweighted p-value: 0.0001

all features
Source-weighted: p-value 0.0001
Target-weighted: p-value 0.0001
Common-support: p-value 0.0020

excluding split feature
Source-weighted: p-value 0.0001
Target-weighted: p-value 0.0001
Common-support: p-value 0.0001
```

- **All features, common-support `p=0.0020`:** a larger p-value alongside
  the collapsed ESS from step 2 reflects lost precision, not a smaller shift.
- **Excluding split feature, common-support `p=0.0001`:** with `2,990`
  effective `source` applications against `856` effective `target`
  applications, the alarm survives. Comparable applicants on the 22
  non-split features also score higher — the risk jump is not driven
  only by profiles outside `source` support. The model does use
  `ExternalRiskEstimate`, lower in `target` by construction of the split, so
  the surviving alarm reflects the other 22 features too.

## Wrap up

- Use `reweight="both"` when neither group covers the full population; here
  it compares the low-risk and higher-risk books where their profiles overlap.
- Interpret every weighted p-value beside its `ESS/n` — see
  [Common-support weighting](../../explanation/common-support-weighting.md).

For concepts, signatures, and the tested statistic, see
[Common-support weighting](../../explanation/common-support-weighting.md),
the [Weighting API](../../api/weighting.md), and
[How the harm test works](../../explanation/harmful-shift-statistic.md).
