# Benign vs harmful shift

**Purpose:** explain why shift does not equal harm, and how to select a score for `Dsos`.
**Read this when:** you receive a shift alarm and need the next question.
**Prerequisites:** read [Before you test](../get-started/before-you-test.md) first. It defines score choice and orientation.

A detectable difference between `source` and `target` is not automatically harm. A shift alarm asks for the next question. The monitoring question is narrower. It tests whether an outcome-tied score moves toward the harmful direction.

## 1. Why shift tests alarm without harm

The p-value shrinks as the sample grows. A harmless difference then produces a small p-value. Equal-distribution tests compare `source` with `target`. They do not test whether a difference matters.

`MannWhitneyU` is a two-sided permutation test. It uses AUROC. AUROC rescales the Mann-Whitney U statistic to [0,1]. `MannWhitneyU` tests whether target-over-source AUROC differs from 0.5. It serves as a rank-based shift screen. It is not an omnibus test. It is not a harm test. It returns plain AUROC as `statistic`.

`Dsos` tests a narrower question. It tests the null of no adverse shift toward higher scores. It does not test distribution identity. It returns a one-sided tail-weighted AUC. It is not AUROC. Call `Dsos` only for a score with a defined harm direction. The separate call records that decision.

## 2. Common score choices

1. Define harm first.
2. Select a score tied to that harm.
3. Orient the score before you test.
4. See [Before you test](../get-started/before-you-test.md) for the full checklist.

| Score | Labels needed? | Harmful direction | Pass to `Dsos` | When it helps |
|---|---:|---|---|---|
| Predicted risk | No | Higher risk | as-is | Output marks harm |
| Confidence (e.g. `LogitGap`) | No | Lower certainty | negate (`-score`) | Early warning before labels |
| Outlier / atypicality | No | Higher atypicality | as-is | Flag unfamiliar inputs |
| Prediction error (Brier, log loss) | Yes | Larger error | as-is | Post-outcome accuracy check |
| Outcome of interest (higher is better) | No | Lower outcome | negate (`-score`) | Compare cohorts or batches |

## Next steps

1. Run [Compare outcomes](../get-started/check-drug-efficacy.md).
2. Run [Monitor model scores](../get-started/monitor-credit.md).
3. Read [How the harm test works](harmful-shift-statistic.md).

## References

- Polyzotis, N. et al. (2019). *Data validation for machine learning.* Proc. MLSys 1:334–347.
