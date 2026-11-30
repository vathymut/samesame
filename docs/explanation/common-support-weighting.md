# Common-support weighting

**Purpose:** explain when to restrict a comparison to overlap, and how to read weighted results.
**Read this when:** groups differ in composition.
**Prerequisites:** read [Before you test](../get-started/before-you-test.md) first. It defines scores and overlap checks.

An unweighted comparison mixes risk differences with composition differences. One group holds observations without counterparts in the other group. The question is whether the alarm persists on shared profiles or comes from non-overlap.

--8<-- "snippets/source-target.txt"

## 1. What common support and weights do

- **Common support:** the feature region with observations from `source` and `target`.
- **Domain probability:** an estimate of $P(\text{target}\mid x)$. It measures target similarity from features.
- **`.overlap()` on a sample test:** it converts probabilities into overlap weights. It down-weights regions with low density in the other group. It returns a weighted copy of the same test class. Call the copy to run the test. Weights do not create missing overlap.
- **ESS:** Kish effective sample size, $(\sum w)^2 / \sum w^2$. It measures the precision of the weighted sample. Check `.ess` on the weighted test. No free-standing ESS helper exists.

## 2. Estimate overlap probabilities correctly

Errors in domain probabilities propagate into weights. A hard cutoff enables a classifier to reproduce the split. Reproducing the split inflates AUROC. Inflated AUROC falsely indicates no overlap.

1. Exclude features that define the comparison.
2. Fit on other features.
3. Calibrate out of sample or out of fold.
4. Calibrate each row outside its own fold.
5. Use `CalibratedClassifierCV` with `cross_val_predict`.
6. Match the target prior. `.overlap()` uses the prior `n_t/(n_s+n_t)` from array sizes.
7. Adjust posterior odds first when calibration used another prior.
8. Keep roles separate. Weights derive from domain probabilities. The tested score stays separate.

--8<-- "snippets/out-of-sample-warning.txt"

## 3. Read results with the ESS gate

Weighting reduces composition bias. Weighting discards information. Use this rule:

- **Healthy ESS, alarm persists:** the signal persists on comparable observations.
- **Healthy ESS, alarm fades:** non-overlap drives the signal.
- **Collapsed ESS, larger p-value:** see the ESS gate in [API Weighting](../api/weighting.md). Report `ESS/n` with each weighted p-value.

## 4. How weighting fits with the tests

`.overlap()` does not change the permutation logic. The call still holds scores fixed. It still shuffles labels. Weights act inside the statistic. Weights shift influence toward shared profiles. The weighted test shows whether the alarm persists on overlap.

## Next steps

1. Run [Weight for common support](../examples/weight-for-common-support.md).
2. Read [API Weighting](../api/weighting.md).
3. Run [Monitor model scores](../get-started/monitor-credit.md).
