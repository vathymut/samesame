# Weight for common support

In [Monitor a credit model](monitor-credit.md), mean predicted risk jumped from
44% in `source` to 73% in `target` (`harm_pvalue` = `0.0001`). That unweighted
test counts every application equally — including extreme `target` applications
with no counterparts in `source`. A skeptic can ask a fair follow-up: *is that
alarm driven only by applicants outside the shared region, or do comparable
applicants score higher too?*

**Common support** is the region of feature space where both `source` and
`target` have observations. [`domain_weights`][samesame.domain_weights]
down-weights observations in regions poorly represented by the other group, and
[`ess`][samesame.ess] (effective sample size) measures how many effective
observations remain before you trust the weighted test.

The `reweight` mode sets which population defines the comparison:

| Method | `reweight` | What it changes | When to use it |
|--------|------------|-----------------|----------------|
| Source-weighted | `"source"` | Reweights `source` toward `target`; `target` weights stay `1.0`. | `source` contains observations in regions with little `target` overlap. |
| Target-weighted | `"target"` | Reweights `target` toward `source`; `source` weights stay `1.0`. | `target` contains observations in regions with little `source` overlap. |
| Common-support | `"both"` | Reweights both groups toward their common support. | Both groups contain observations in regions with little overlap. |

## Prerequisites

Complete [Monitor a credit model](monitor-credit.md) first. This example uses
the same HELOC split (`ExternalRiskEstimate > 63` for `source`, `<= 63` for
`target`), source-trained risk model, and variables:

- `X_source`, `X_target`: `source` and `target` feature matrices
- `source_risk`, `target_risk`: out-of-bag `source` and out-of-sample `target` predicted-risk scores
- `ss`: `samesame`, imported as `import samesame as ss`
- `np`: NumPy, imported as `import numpy as np`

As in `monitor-credit.md`, `source_risk` and `target_risk` must be out of
sample or out of fold so the permutation test remains valid.

The standalone script is
[`common_support_heloc.py`](https://github.com/vathymut/samesame/blob/main/docs/examples/credit/common_support_heloc.py).

## 1. Estimate domain probabilities (and watch for the split rule)

First, fit a domain classifier to estimate each application's domain
probability `P(target|x)`. `CalibratedClassifierCV` calibrates the random
forest's probabilities to track observed frequencies. Wrapping it in
`cross_val_predict` returns out-of-fold domain probabilities for each row:
each prediction comes from training folds only, so predicted rows do not fit or
calibrate their own probabilities.

Because `ExternalRiskEstimate > 63` defines the split, `source` and `target`
have zero true overlap on that feature. Compare two domain classifiers — one
fit on all 23 features, and one fit on the remaining 22 bureau features after
excluding `ExternalRiskEstimate`:

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-domain"
```

To summarize discrimination and probability shift for each model, compute a
descriptive ROC AUC of the domain classifier (the rank-based separation that
[`shift_pvalue`][samesame.shift_pvalue] tests) and mean `P(target|x)` by
group:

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

| Metric | All features | Excluding split feature |
|---|---:|---:|
| Domain AUC | 1.000 | 0.951 |
| Mean `source` probability | 0.001 | 0.094 |
| Mean `target` probability | 0.996 | 0.673 |

When `ExternalRiskEstimate` is included, the domain classifier recovers the
deterministic split rule (`Domain AUC = 1.000`) and pushes domain probabilities
to `0` and `1`. Excluding `ExternalRiskEstimate` asks a useful question
instead: how much do `source` and `target` overlap across the other 22 bureau
features? Discrimination remains strong (`0.951`), but the probability
distributions now share support.

Keep domain probabilities separate from `source_risk` and `target_risk`: they
build the weights, while predicted risk remains the score tested by
`harm_pvalue`. Pass calibrated out-of-sample or out-of-fold estimates of
`P(target|x)`; `domain_weights` treats them as calibrated under the target
prior `n_t / (n_s + n_t)` implied by the array sizes (adjust posterior odds
first if calibrated under a different prior).

## 2. Check effective sample size before testing

Never read a weighted p-value without checking [`ess`][samesame.ess] first. Pass
the out-of-fold domain probabilities to
[`domain_weights`][samesame.domain_weights] with `shrinkage=0.5`. With
`reweight="both"`, `0.5` gives symmetric common-support overlap weights;
`0` uses unshrunk density ratios for one-sided modes, and `1` gives uniform
weights:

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

`ess` catches the broken comparison right away:

- **With the split feature included (`all features`), `target` ESS collapses from `2,188` to `22` (`1%` of the sample)** under target-weighted and common-support weighting. Weighting cannot create overlap across a hard cutoff where none exists; practically all `target` weight piles onto 22 boundary rows near `ExternalRiskEstimate = 63`.
- **Without the split feature (`excluding split feature`), `target` ESS recovers to `856/2,188`** alongside `2,990/7,683` in `source`. Across the other 22 bureau features, hundreds of applications sit in common support.

## 3. Run the weighted harm test

Now pass the stored weights to [`harm_pvalue`][samesame.harm_pvalue] and
compare all three weighting modes against the unweighted baseline:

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

Read the p-values together with `ess` to get the full diagnostic picture:

1. **Why `0.0020` under `all features` is a sample-size artifact, not a smaller shift:** Common-support weighting with the split feature softens the p-value from `0.0001` to `0.0020` because `target` is down to `22` effective observations. A larger weighted p-value when `ESS` collapses reflects lost precision, not evidence that the groups match.
2. **Why `0.0001` under `excluding split feature` answers the skeptic:** When we match `2,990` effective `source` applications against `856` effective `target` applications across the 22 non-split bureau features (`reweight="both"`), `harm_pvalue` stays at `0.0001`. The predicted-risk jump is **not** driven only by extreme `target` profiles outside `source` support — even among applicants with comparable profiles on the other 22 bureau features, `target` applicants score higher. This is consistent with the risk model using `ExternalRiskEstimate`, which is lower in `target` by construction of the split.

## Takeaways

- **Use `reweight="both"` when neither group covers the full population:** The HELOC split pairs a low-risk `source` book against a higher-risk `target` book, so common-support weighting compares the two books where their feature profiles overlap.
- **Treat `ess` as a gatekeeper before reading p-values:** Keep structural split rules out of the domain classifier and always report `ESS/n` alongside weighted p-values. When `ESS` collapses (`22/2,188`), the groups barely overlap on the domain features.
- **Use surviving alarms to rule out differences in the mix of weighted features:** When `harm_pvalue` still rejects under `reweight="both"` at a healthy `ESS` (`856/2,188`), differences in feature composition on the weighted features alone do not explain the adverse shift.

For function signatures and weight formulas, see [Weighting API](../../api/weighting.md). For the tail-weighted ROC statistic tested by `harm_pvalue`, see [How the harm test works](../../explanation/harmful-shift-statistic.md).
