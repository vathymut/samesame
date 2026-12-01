# How to fix common mistakes

**Task:** check the setup before you rely on a test result.
**You need:** a test, the values you plan to compare, and the question you want answered.
**Prerequisites:** for `Dsos`, decide which direction means worse before you run the test.

Most avoidable problems start in the setup. Check these items before you rely on a result.

## 1. Choose one score for each question

Risk, confidence, prediction error, and outcomes answer different questions. Choose a score that matches the concern, and test each score separately. A risk change alone does not show that prediction error increased. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for examples.

## 2. Make sure higher values mean more harm

Decide what “worse” means before using `Dsos`. Higher values must mean more harm. If lower values mean worse outcomes, reverse the sign before testing.

## 3. Use predictions the model did not train on

If a model produced the values, use predictions for cases it did not train on. These can come from a held-out set, out-of-bag predictions, or cross-validation. For weighting, estimate group probabilities without using the same cases to train the classifier. See [Monitor model scores](../tutorials/monitor-credit.md) and [Common-support weighting](../explanation/common-support-weighting.md).

## 4. Keep paired model inputs aligned

For `DeLong` and `Venkatraman`, both models must predict the same cases in the same order, with the same known outcomes. Results are matched by row position. See [Compare models](../tutorials/compare-scorers.md).

## 5. Check how much information weighting leaves

Weighting can give a few observations much more influence than the rest. Check `.ess` before reading a weighted p-value. A low effective sample size (`ESS`) means the result is less precise—not reassuring. See [API: Weighting](../reference/weighting.md).

For repeatable permutation results, also record the seed and `n_permutations`. See [Report a result](report-a-result.md).

**Recap:** choose a score for the question, orient it before testing harm, use out-of-sample values, keep paired rows aligned, and check ESS before interpreting a weighted result.

## Next steps

1. Follow [Quickstart](../tutorials/quickstart.md) to run a first test.
2. Use [Report a result](report-a-result.md) to record the setup and result.

--8<-- "snippets/abbreviations.txt"
