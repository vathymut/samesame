# Benign vs harmful shift

**Purpose:** explain why a detected change does not automatically mean harm.
**Read this when:** an alert fires and you need to decide what to check next.
**Prerequisites:** name the outcome or model failure you want to watch. See [Choose a test](test-choice.md) to match the question to a test.

A system can behave differently without causing worse outcomes. `source` is the reference group; `target` is the group under review. A change in one measure may be important, harmless, or unrelated to the outcome you care about. No single measure can catch every kind of problem.

## 1. Why an alert is not a verdict

With enough observations, even a small difference can produce a small p-value. That tells you the data are hard to explain as no difference; it does not tell you whether the difference matters. Retraining after every alert can waste effort.

`MannWhitneyU` compares the ordering of values in the two groups. Its `statistic` is an AUROC: a value of 0.5 means values from the groups are equally likely to rank above one another. The test asks whether the AUROC differs from 0.5. It can flag a change in ordering, but it does not check every possible distribution change or decide whether the change is harmful.

`Dsos` checks a more specific concern: whether the group under review has moved into the high end of a measure you have linked to harm. Its statistic gives more attention to that tail. It is not the same as AUROC. Use it only after deciding what higher values mean for the outcome you care about.

## 2. Choose a measure that reflects the concern

1. Define harm first.
2. Choose a measure that can reveal that harm.
3. Make higher values mean worse outcomes. If lower values mean worse outcomes, reverse the sign before calling `Dsos`.

| Score | Labels needed? | Harmful direction | Pass to `Dsos` | When it helps |
|---|---:|---|---|---|
| Predicted risk | No | Higher risk | as-is | Flag a group that the model estimates to be riskier |
| Confidence (e.g. `LogitGap`) | No | Lower certainty | negate (`-score`) | Watch for less certain predictions before outcomes arrive |
| Outlier / atypicality | No | More unusual inputs | as-is | Find cases unlike those seen before |
| Prediction error (Brier, log loss) | Yes | Larger error | as-is | Check accuracy after outcomes arrive |
| Outcome of interest (higher is better) | No | Lower outcome | negate (`-score`) | Compare groups or batches on a real outcome |

The same measure can mean different things in different settings. State the concern first, then check whether the measure represents it. A change in a measure is not automatically a change in the real outcome.

## Next steps

1. Follow [Compare outcomes](../tutorials/check-drug-efficacy.md) for a real outcome example.
2. Follow [Monitor model scores](../tutorials/monitor-credit.md) to compare risk, confidence, and error.
3. Read [How the harm test works](harmful-shift-statistic.md) for the test's tail focus.

## Reference

- Polyzotis, N. et al. (2019). *Data validation for machine learning.* Proc. MLSys 1:334–347.

--8<-- "snippets/abbreviations.txt"
