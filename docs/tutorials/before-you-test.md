# Tutorial: Before you test

**Purpose:** complete the checklist before you call a test.
**You need:** a question plus one score per observation.
**You learn:** orient the score, keep inputs valid, run the holder, fix randomness.
**Prerequisites:** run [Quickstart](quickstart.md) first. It shows the four holder steps.

Most bad results come from setup, not math. This checklist locks the question and the inputs before you test.

## 1. Choose one score per observation

1. Select one outcome-relevant score for each observation.
2. Use predicted risk, confidence, outlier score, prediction error, or an outcome.
3. Compare that score between `source` (often training data) and `target` (often current deployment).

You hold one score definition. Each score answers a separate question, so test each score separately. One result never covers every harm.

## 2. Orient the score so higher means more harm

1. Pass scores as-is when higher values mark worse outcomes.
2. Negate scores when lower values mark worse outcomes.
3. Use `Dsos` only for a score with a defined harmful direction.

| Score state | Action before `Dsos` | Example |
|---|---|---|
| Higher values are worse | Pass scores as-is | Predicted risk, prediction error, atypicality |
| Lower values are worse | Negate scores (`-score`) | Confidence, higher-is-better outcomes |

You hold an oriented score. Read [Choose a test](../explanation/test-choice.md) for test choice.

## 3. Keep model-derived inputs out of sample

--8<-- "snippets/out-of-sample-warning.txt"

The rule covers two input types:

- **Scores** from a model. Use out-of-bag, held-out, or cross-fitted predictions for tested observations.
- **Domain probabilities** for overlap weights. Calibrate probabilities out of sample or out of fold.

Your inputs are now valid. Valid inputs keep the p-value honest.

## 4. Keep paired inputs aligned

Paired tests compare two models on shared labels. Order is positional in paired holders.

1. Use the same observations for candidate and reference.
2. Fix labels before you compare models.
3. Derive both scores out of sample or out of fold.
4. Select `alternative` before you call `DeLong`.

Your pairs are now aligned. Labels stay fixed while models swap.

## 5. Run each test in four steps

--8<-- "snippets/holder-steps.txt"

Configuration returns a new holder and keeps the old holder unchanged. See [API Testing](../reference/testing.md) for full contracts.

## 6. Fix randomness for reproducibility

1. Fix `seed` for each permutation test.
2. Fix `n_permutations` for each permutation test.
3. Report both values with the result.

`seed` accepts `None`, `int`, `Generator`, or `SeedSequence`. Use `np.random.default_rng(12345)` in tutorials and reports.

**Recap:** you hold a question, an oriented score, valid inputs, and a test plan. Keep this checklist beside each run. Clean setup makes results easy to trust.

## Next steps

1. Read [Choose a test](../explanation/test-choice.md). It matches the test to the question.
2. Run [Compare outcomes](check-drug-efficacy.md).
3. Run [Monitor model scores](monitor-credit.md).
4. Run [Compare models](compare-scorers.md).
5. Read [Report a result](../how-to/report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
