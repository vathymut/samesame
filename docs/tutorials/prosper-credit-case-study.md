# Tutorial: Prosper credit case study

Follow one portfolio of 36-month Prosper loans from new-vintage scores to
observed defaults. Each act uses a different question from `samesame` on the
same dataset.

**Decision:** when scores move or forecasts drift, is the change harm, loan
mix, model ranking, or calibration?

The analysis-ready data come from Mendeley Data (DOI
[10.17632/6r6c3fhxtd.4](https://doi.org/10.17632/6r6c3fhxtd.4)). The full
script is
[`prosper_case_study.py`](https://github.com/vathymut/samesame/blob/main/docs/code/tutorials/prosper_case_study.py).

## The portfolio and the split plan

Use only 36-month loans. Higher predicted default risk means more harm.

| Cohort | Use |
|---|---|
| 2007 | Sample 9,000 loans to fit the stress-era model for the overprediction check. |
| 2009–2010 | Split into 75% development and 25% holdout with seed 2026. Fit the calm model on development. Use the holdout as the reference group, the paired model holdout, and the within-band check. |
| 2011 | Candidate cohort for Acts 1 and 2, and the monitoring cohort for Act 4. |

All models use the same survival-model family: `hazardous.SurvivalBoost` with
cause 1 (default) as the cause of interest. The features are `amount`, `rate`,
`dti`, and `cscore`; missing values stay missing. The script uses
`ipcw_strategy="kaplan-meier"` for speed. For production monitoring, the
`SurvivalBoost` default `"alternating"` supports censoring that depends on
covariates.

```python
--8<-- "code/tutorials/prosper_case_study.py:splits"
```

```text
Calm development loans: 5741
Calm holdout loans: 1914
2011 candidate loans: 9651
2007 stress sample: 9000
```

The model settings are fixed:

```python
--8<-- "code/tutorials/prosper_case_study.py:model"
```

## 1. Did the scores move? {#act-1}

Score the 2009–2010 holdout and the 2011 cohort with the calm model. Both are
out-of-sample predictions from the model fit on 2009–2010 development. The
risk score is each loan's predicted default probability by month 24.

```python
--8<-- "code/tutorials/prosper_case_study.py:act1-model"
```

Run `rank_shift` for any rank difference and `adverse_shift` for movement into
the high-risk tail:

```python
--8<-- "code/tutorials/prosper_case_study.py:act1-tests"
```

```text
rank_shift: p-value=0.0002, AUROC=0.5456
adverse_shift: p-value=0.3232, statistic=0.0844
```

`rank_shift` rejects exchangeable labels. Candidate scores tend to rank above
reference scores, with AUROC 0.5456. `adverse_shift` does not reject: p = 0.3232
and the tail-weighted AUC is 0.0844. The data show a rank difference, but not
clear movement into the harmful high-risk tail.

The two tests ask different questions. See [Compare score groups](../guides/compare-score-groups.md)
for the same contrast on the smaller drug-relief data.

## 2. Is the shift just loan mix? {#act-2}

The two cohorts differ in loan amount, rate, debt-to-income ratio, and credit
score. Estimate calibrated out-of-fold probabilities `P(2011 | x)` with a
logistic regression on those features, then build overlap weights.

```python
--8<-- "code/tutorials/prosper_case_study.py:act2-probs"
```

```text
Weight ESS: candidate=8648.32, reference=1664.24
```

Most of each cohort remains after weighting: 8,648 of 9,651 candidate loans and
1,664 of 1,914 reference loans. The two groups have usable common support.

```python
--8<-- "code/tutorials/prosper_case_study.py:act2-tests"
```

```text
Weighted rank_shift: p-value=0.0002, AUROC=0.4571
Weighted adverse_shift: p-value=1.0000, statistic=0.0587
```

The rank difference remains after weighting. The weighted AUROC is 0.4571,
below 0.5, while the unweighted AUROC was 0.5456. Weighted and unweighted
statistics describe different populations, so the change in direction does not
mean the tests disagree. It shows that the rank difference depends on the loan
mix.

The weighted adverse-shift test gives p = 1.0000. After adjusting for mix,
there is still no evidence of movement into the harmful tail.

The p-value treats the estimated probabilities as fixed. It does not account
for uncertainty in the weights, and it is not a test of balance or a causal
effect. See [Weight for overlap](../guides/weight-for-overlap.md).

These tests compare score distributions. They do not test whether the model
predicts the right default level. Act 4 checks that.

## 3. When outcomes mature, which model ranks better? {#act-3}

All 1,914 holdout loans have an observed 24-month status. Of these, 208
defaulted by month 24.

```python
--8<-- "code/tutorials/prosper_case_study.py:act3-labels"
```

Fit two models on the same development rows. The incumbent uses only
`cscore`. The challenger uses all four features. Score the same holdout loans
with both models.

```python
--8<-- "code/tutorials/prosper_case_study.py:act3-tests"
```

```text
Incumbent AUROC: 0.5908
Challenger AUROC: 0.6447
auroc_difference: p-value=0.0025, difference=0.0538
roc_curve_difference: p-value=0.0001, gap=77643.0000
```

The challenger AUROC is 0.0538 higher. The default two-sided DeLong test gives
p = 0.0025, so the data show evidence that the challenger ranks cases better
overall. The Venkatraman-Begg test gives p = 0.0001: the curves differ across
operating points.

The ROC gap is a raw sum over rank thresholds. Its scale grows with the sample
size, so do not compare `77643.0` with values from another dataset or package.
The p-value is the evidence. In general, one test can reject while the other
does not: equal AUROC values do not imply identical curves.

![ROC curves for the incumbent and challenger on the paired 24-month holdout](../assets/prosper_model_roc.svg)

See [Compare models](../guides/compare-models.md) for the two questions and the
[`auroc_difference`](../reference/api.md#samesame.auroc_difference) and
[`roc_curve_difference`](../reference/api.md#samesame.roc_curve_difference) API
entries for exact options.

## 4. Does the forecast still match the book? {#act-4}

Build an observed default CIF band on quarterly months 3 to 24. Month 3 is not
evaluated because no loan has defaulted by then, so the observed estimate is 0
and is not an interior point. All three checks evaluate 7 of 8 grid points.
`gof_test` warns that the non-evaluated point is omitted; this is expected.

```python
--8<-- "code/tutorials/prosper_case_study.py:act4-scenarios"
```

```text
Within band: p-value=0.2710, statistic=1.72, evaluated=7/8, inside=7/7
Within band at 12 months: observed=0.052, predicted=0.048
Within band at 24 months: observed=0.109, predicted=0.120
Overprediction: p-value=0.0010, statistic=31.92, evaluated=7/8, inside=0/7
Overprediction at 12 months: observed=0.047, predicted=0.145
Overprediction at 24 months: observed=0.110, predicted=0.295
Underprediction: p-value=0.0010, statistic=14.11, evaluated=7/8, inside=1/7
Underprediction at 12 months: observed=0.075, predicted=0.051
Underprediction at 24 months: observed=0.164, predicted=0.129
```

**Within band.** The calm model is fit on 2009–2010 development and tested on
its holdout. All seven evaluated points sit inside the band. At 24 months, the
observed default CIF is 0.109 and the predicted value is 0.120. The goodness-of-fit
p-value is 0.2710. The forecast is consistent with this portfolio.

**Overprediction.** Fit on 2007 stress-era loans and monitor 2009–2010. None of
the seven evaluated points sits inside the band. At 24 months, the observed
value is 0.110 and the predicted value is 0.295. The forecast is too high.

**Underprediction.** Fit on 2009–2010 development and monitor 2011. One of the
seven evaluated points sits inside the band. At 24 months, the observed value is
0.164 and the predicted value is 0.129. The forecast is too low.

![Three CIF monitoring checks: within band, overprediction, and underprediction](../assets/prosper_cif_monitoring.svg)

Act 1 compared score distributions across cohorts. Act 4 compares the predicted
default curve with observed outcomes. A model can show no adverse score shift
and still miss the level of defaults in a new cohort.

The band covers the observed CIF, not a prediction interval for future loans.
`gof_test` holds the forecast fixed and does not include uncertainty from model
fitting. The test checks one marginal predicted CIF, not individual-level
calibration. For repeated monitoring, define the grid, comparisons, and alert
policy in advance.

See [Monitor a CIF](../guides/monitor-cif.md), [CIF bands](../concepts/cif-bands.md),
and the [`CIF`](../reference/api.md#samesame.CIF) API entry.

## What the case study shows

- `rank_shift` found a rank difference between cohorts.
- `adverse_shift` found no clear movement into the high-risk tail.
- `OverlapWeights` changed the population of the comparison and confirmed that
  the rank difference remained while the harm question stayed quiet.
- `auroc_difference` and `roc_curve_difference` showed that the challenger
  ranked better and that the two curves differed.
- `CIF.band` and `gof_test` found a forecast inside the band, one too high, and
  one too low as the portfolio changed.

## Run the case study

The tutorial has its own dependency group so the docs build stays small:

```bash
uv sync --group tutorial
uv run --group tutorial python docs/code/tutorials/prosper_case_study.py
```

The script downloads and caches the CSV at
`~/.cache/samesame/prosper_analysis.csv`. Set `PROSPER_DATA` to use another
path. It prints the results above and writes the two figures to `docs/assets/`.
The data download and model fits are not part of the fast docs tests. Package
versions and the fixed seeds control the recorded values.
