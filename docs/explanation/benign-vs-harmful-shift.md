# Benign vs harmful shift

**Purpose:** explain why shift does not equal harm, and how to select a score for `Dsos`.
**Read this when:** you receive a shift alarm and need the next question.
**Prerequisites:** read [Before you test](../tutorials/before-you-test.md) first for orientation, then [Choose a test](test-choice.md) for score choice.

A detectable difference between `source` and `target` is not automatically harm. No single score sees the whole shift — one score can miss a change another catches.

## 1. Why shift tests alarm without harm

Large samples turn trivial shifts into small p-values. Equal-distribution tests compare `source` with `target`. They do not test whether a difference matters. When each alarm triggers retraining, teams spend effort with no gain.

`MannWhitneyU` is a two-sided permutation test. It uses Area Under the Receiver Operating Characteristic curve (AUROC). AUROC rescales the Mann-Whitney U statistic to [0,1]. `MannWhitneyU` tests whether target-over-source AUROC differs from 0.5. It works as a rank-based shift screen. It is neither an omnibus test nor a harm test. It returns plain AUROC as `statistic`. Distribution tests at ML scale are "too sensitive and also uninformative" (Polyzotis et al. 2019). The harm test takes a narrower view.

`Dsos` tests a narrower question. It tests the null of no adverse shift toward higher scores. It does not test distribution identity. It returns a one-sided tail-weighted AUC. It is not AUROC. Call `Dsos` only for a score with a defined harm direction. That separate call records your choice.

## 2. Common score choices

1. Define harm first.
2. Select a score tied to that harm.
3. Orient the score before you test.
4. See [Before you test](../tutorials/before-you-test.md) for the full checklist.

| Score | Labels needed? | Harmful direction | Pass to `Dsos` | When it helps |
|---|---:|---|---|---|
| Predicted risk | No | Higher risk | as-is | Output marks harm |
| Confidence (e.g. `LogitGap`) | No | Lower certainty | negate (`-score`) | Early warning before labels |
| Outlier / atypicality | No | Higher atypicality | as-is | Flag unfamiliar inputs |
| Prediction error (Brier, log loss) | Yes | Larger error | as-is | Post-outcome accuracy check |
| Outcome of interest (higher is better) | No | Lower outcome | negate (`-score`) | Compare cohorts or batches |

Name the harm first. Test it second. A score without a harm direction cannot show harm.

## Next steps

1. Run [Compare outcomes](../tutorials/check-drug-efficacy.md).
2. Run [Monitor model scores](../tutorials/monitor-credit.md).
3. Read [How the harm test works](harmful-shift-statistic.md).

## Reference

- Polyzotis, N. et al. (2019). *Data validation for machine learning.* Proc. MLSys 1:334–347.

--8<-- "snippets/abbreviations.txt"
