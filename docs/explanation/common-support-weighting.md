# Common-support weighting

**Purpose:** explain when to restrict a comparison to overlap, and how to read weighted results.
**Read this when:** groups differ in composition.
**Prerequisites:** source and target groups with different feature mixes. Use common-support weighting to check whether a result persists among comparable observations.

An unweighted comparison mixes risk differences with composition differences. Some observations have no counterpart in the other group. The question is whether the alarm persists on shared profiles.

--8<-- "snippets/source-target.txt"

```mermaid
graph TD
  A[Features X] --> B[Estimate P target given X out of fold]
  B --> C[Call overlap to build weights]
  C --> D[Check ESS gate]
  D -->|Healthy ESS| E[Read weighted p-value]
  D -->|Collapsed ESS| F[Stop precision is lost]
```

## 1. What common support and weights do

- **Common support:** the feature region with observations from `source` and `target`.
- **Domain probability:** an estimate of $P(\text{target}\mid x)$. It measures target similarity from features.
- **`.overlap()` on a sample test:** it converts probabilities into overlap weights, down-weighting regions with low density in the other group. It returns a weighted copy of the same test class. Call the copy to run the test. Weights do not create missing overlap.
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

Use out-of-sample or out-of-fold probabilities so each row is excluded from fitting and calibrating its own domain probability. The [weighting guide](../how-to/weight-for-common-support.md) works through this process.

## 3. Read results with the ESS gate

Weighting reduces composition bias but discards information. That trade needs the ESS gate. See the ESS gate in [API Weighting](../reference/weighting.md).

## 4. How weighting fits with the tests

`.overlap()` does not change the permutation logic. The call still holds scores fixed and shuffles labels. Weights act inside the statistic, shifting influence toward shared profiles. The weighted test asks whether the alarm persists on overlap. No overlap means no verdict.

## Next steps

1. Run [Weight for common support](../how-to/weight-for-common-support.md).
2. Read [API Weighting](../reference/weighting.md).
3. Run [Monitor model scores](../tutorials/monitor-credit.md).

--8<-- "snippets/abbreviations.txt"
