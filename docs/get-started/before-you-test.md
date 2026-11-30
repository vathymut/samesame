# Before you test

Use this checklist before you call a test. Scores change for many reasons. Only some changes need action. The right test depends on the question and on score meaning. Explicit choices record the question and the orientation.

## 1. Choose one score per observation

1. Select one outcome-relevant score for each observation.
2. Use predicted risk, confidence, outlier score, prediction error, or an outcome.
3. Compare that score between `source` and `target`.

Each score answers a separate question.

## 2. Match the test to the question

| Question | Test |
|---|---|
| Is target-over-source AUROC different from 0.5? | `MannWhitneyU` |
| Did `target` move into the harmful high-score tail? | `Dsos` |
| Is candidate AUROC different from reference AUROC? | `DeLong` |
| Do the paired curves differ in shape? | `Venkatraman` |

`MannWhitneyU` detects rank-based shift. It does not detect each distribution change. `Dsos` tests one-sided harm. It needs higher scores to mark more harm.

## 3. Orient the score so higher means more harm

`Dsos` is one-sided toward higher scores. Decide orientation from score meaning.

1. Pass scores as-is when higher values mark worse outcomes.
2. Negate scores when lower values mark worse outcomes.
3. Use `Dsos` only for a score with a defined harmful direction.

| Score state | Action before `Dsos` | Example |
|---|---|---|
| Higher values are worse | Pass scores as-is | Predicted risk, prediction error, atypicality |
| Lower values are worse | Negate scores (`-score`) | Confidence, higher-is-better outcomes |

## 4. Keep model-derived inputs out of sample

--8<-- "snippets/out-of-sample-warning.txt"

The rule covers two input types:

- **Scores** from a model. Use out-of-bag, held-out, or cross-fitted predictions for tested observations.
- **Domain probabilities** for overlap weights. Calibrate probabilities out of sample or out of fold.

## 5. Keep paired inputs aligned

Paired tests compare two scorers on shared labels.
Order is positional in paired holders.

1. Use the same observations for candidate and reference.
2. Fix labels before you compare scorers.
3. Derive both scores out of sample or out of fold.
4. Select `alternative` before you call `DeLong`.

## 6. Run each test in four steps

Each test uses the same holder pattern.

1. Make holder with data.
2. Configure holder.
3. Call holder.
4. Read `pvalue`.

Configuration returns a new holder. It keeps the old holder unchanged. See [API Testing](../api/testing.md) for full contracts.

## 7. Fix randomness for reproducibility

1. Fix `seed` for each permutation test.
2. Fix `n_permutations` for each permutation test.
3. Report both values with the result.

`seed` accepts `None`, `int`, `Generator`, or `SeedSequence`. Use `np.random.default_rng(12345)` in tutorials and reports.

## 8. Know what a p-value means

- A **small p-value** supplies evidence against the null in the tested direction. It signals shift or movement toward the harmful tail. It does not measure size or importance.
- A **large p-value** does not prove equivalence. It does not prove safety. Sample size limits detection. The score limits what the test detects.

You now hold a question, an oriented score, and a test plan. Run one tutorial next.

## Next steps

- Run [Compare outcomes](check-drug-efficacy.md).
- Run [Monitor model scores](monitor-credit.md).
- Run [Compare scorers](compare-scorers.md).
