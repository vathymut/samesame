# Weight for common support

This tutorial builds on [Monitor a credit model](monitor-credit.md). The
unweighted harm test there found movement toward higher predicted risk.
Every observation counted the same, including rows in regions with
little overlap.

**Common support** is the part of feature space — the combinations of feature
values — where both groups have observations.
Here we ask whether the harmful shift persists when rows in thinly shared
regions count for less.

The three methods change who gets down-weighted:

| Method | What it changes | When to use it |
|--------|-----------------|----------------|
| **Source-weighted** | Reweights source toward target; target stays as is. | Source holds rows in regions with little target overlap. |
| **Target-weighted** | Reweights target toward source; source stays as is. | Target holds rows in regions with little source overlap. |
| **Common-support** | Reweights both groups toward their shared ground. | Both groups hold rows in thinly shared regions. |

## Prerequisites

Complete [Monitor a credit model](monitor-credit.md) first. This tutorial uses
the same HELOC split, source-trained risk model, and variables:

- `X_train`, `X_deployment`: source and target features
- `train_risk`, `deployment_risk`: source and target predicted-risk scores
- `ss`: `samesame`, imported as `import samesame as ss`
- `np`: NumPy, imported as `import numpy as np`

The complete standalone script is
[`common_support_heloc.py`](https://github.com/vathymut/samesame/blob/main/docs/examples/weighting/_code/common_support_heloc.py).

## Estimate domain probabilities

First, estimate each applicant's chance of belonging to the target
group with a domain classifier. `CalibratedClassifierCV` adjusts the random
forest's probabilities so they track observed frequencies. The
`cross_val_predict` call scores each row with a model that did not
see that row.

Because `ExternalRiskEstimate` defines the split, compare domain probabilities
with that feature included and excluded. With it, the domain model can use the
split rule directly; without it, the model must rely on the other features.

```python
--8<-- "snippets/heloc-split.py:heloc-domain"
probability_sets = {
    label: (
        probabilities[split.values == 0],
        probabilities[split.values == 1],
    )
    for label, probabilities in domain_probabilities.items()
}
```

The table compares the two domain models. ROC AUC (area under the receiver
operating characteristic curve) shows how well each separates source from
target: `0.5` is chance; values farther from `0.5` mean stronger separation.
Effective sample size (ESS) summarizes weight concentration. Compare it with
the group size: a low `ESS/n` means a few rows carry most of the
weight.

| Metric | All features | Excluding split feature |
|---|---:|---:|
| Domain AUC | 1.000 | 0.951 |
| Mean source probability | 0.001 | 0.094 |
| Mean target probability | 0.996 | 0.673 |
| Common-support source ESS | 2,530 | 2,988 |
| Common-support target ESS | 23 | 856 |
| Common-support p-value | 0.0019 | 0.0001 |

Including the split feature yields near-perfect domain separation and very
extreme probabilities. Excluding it gives more overlap and lifts the
target effective sample size. The classifier still separates the groups
well.

Keep these domain probabilities separate from `train_risk` and
`deployment_risk`. Use them to build the weights. Predicted risk stays
the score tested for harmful movement.

## Compare the three weighting methods

Start from the unweighted result in the credit example and compare all three
weighting methods under both probability models, with `worse` and the random
seed fixed. The code uses `shrinkage=0.5`, which blends raw importance weights
(density ratios) halfway toward uniform weights. `0` keeps the raw density
ratio; `1` is uniform weights, so no correction. Check effective sample size
before lowering shrinkage toward `0`.

```python
unweighted = ss.test_harm(
    source=train_risk,
    target=deployment_risk,
    worse="higher",
    rng=np.random.default_rng(12345),
)
print(f"Unweighted p-value: {unweighted.pvalue:.4f}")

for label, (source_prob, target_prob) in probability_sets.items():
    print(f"\n{label}")
    weighted_results = {}
    for method, reweight in [
        ("Source-weighted", "source"),
        ("Target-weighted", "target"),
        ("Common-support", "both"),
    ]:
        weights = ss.domain_weights(
            source=source_prob,
            target=target_prob,
            reweight=reweight,
            shrinkage=0.5,
        )
        weighted_results[method] = ss.test_harm(
            source=train_risk,
            target=deployment_risk,
            worse="higher",
            weights=weights,
            rng=np.random.default_rng(12345),
        )
    for method, result in weighted_results.items():
        print(f"{method}: p-value {result.pvalue:.4f}")
```

Expected output:

```text
Unweighted p-value: 0.0001

all features
Source-weighted: p-value 0.0001
Target-weighted: p-value 0.0001
Common-support: p-value 0.0019

excluding split feature
Source-weighted: p-value 0.0001
Target-weighted: p-value 0.0001
Common-support: p-value 0.0001
```

The harmful shift stays detectable under all three methods and both
domain-model settings. With all features, common-support weighting gives
a less extreme p-value and highly concentrated target weights. Excluding the
split feature raises target ESS and lowers the p-value. The smaller p-value
alone does not mean the shift is larger.

## Check effective sample size

P-values do not show whether a few observations dominate the weighted result.
Compare each group's ESS with its sample size for every weighting policy:

```python
for label, (source_prob, target_prob) in probability_sets.items():
    print(label)
    for method, reweight in [
        ("source-weighted", "source"),
        ("target-weighted", "target"),
        ("common-support", "both"),
    ]:
        weights = ss.domain_weights(
            source=source_prob,
            target=target_prob,
            reweight=reweight,
            shrinkage=0.5,
        )
        ess = weights.effective_sample_size()
        print(
            f"{method}: ESS source {ess.source:.0f}/{len(source_prob)}, "
            f"target {ess.target:.0f}/{len(target_prob)}"
        )
```

Expected output:

```text
all features
source-weighted: ESS source 2530/7683, target 2188/2188
target-weighted: ESS source 7683/7683, target 23/2188
common-support: ESS source 2530/7683, target 23/2188

excluding split feature
source-weighted: ESS source 2988/7683, target 2188/2188
target-weighted: ESS source 7683/7683, target 856/2188
common-support: ESS source 2988/7683, target 856/2188
```

Source-weighting leaves target ESS at `n`; target-weighting leaves source ESS
at `n`; common-support weighting lowers ESS in both groups. Target ESS is
`23/2188` with the split feature and `856/2188` without it, showing how
strongly the feature concentrates target weights. Report ESS with each result.

## Choose the method for this comparison

The HELOC split sets a low-risk source against a higher-risk target. Neither
group is the natural reference for an overlap-adjusted comparison.
The all-feature domain model uses the split variable directly, so it draws
an extremely narrow common-support region. Excluding that feature still
separates the groups but yields less concentrated weights. Reporting both
settings shows how sensitive the answer is to the split variable. To keep
weights independent of the split rule, prefer the model without it.

## Interpret the comparison

- After weighting, a changed p-value alone does not tell you whether
  thin-overlap rows drove the unweighted result. Weighting also changes
  precision, so read score distributions and ESS alongside it.
- When harmful movement stays detectable under both domain-model
  settings, the evidence persists across these two weighted comparisons.
- A low ESS means a few rows carry most of the weight. It does not
  automatically invalidate the permutation p-value, but it calls for caution:
  report ESS with each result.

For the weighting API, see [Importance weights](../../api/weighting.md). For
the statistic being tested, see [How the harm test works](../../explanation/harmful-shift-statistic.md).
