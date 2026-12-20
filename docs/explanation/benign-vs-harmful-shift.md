# Benign vs harmful shift

The scores moved. Nobody is worse off — yet. A change in behavior is not a change in outcomes, and confusing the two starts false alarms.

A system can behave differently without causing worse outcomes. `candidate` is the group under review; `reference` is the baseline. A change is *benign* when it does not make the group under review worse off. It is *adverse*, or *harmful*, when it does. Choose a score that reflects the problem you want to catch: no single score can reveal every kind of problem.

--8<-- "snippets/out-of-sample-warning.txt"

## Choose a score linked to the concern

Pick the witness before you call it. `rank_shift` summarizes whether scores in one group tend to rank higher and tests against an exchangeable-label permutation null. `adverse_shift` (the D-SOS test) tests the high end of a score you linked to harm. For `adverse_shift`, higher values must mean worse outcomes; reverse the sign if lower values are worse.

Cross-examine the witness. The D-SOS null is that the candidate sample is not substantively worse than the reference sample. It is not a null of equal distributions. `adverse_shift` is one-sided by design, so a candidate sample that shifts toward lower scores does not raise an alarm.

The R [`dsos`](https://cran.r-project.org/web/packages/dsos/index.html) package uses the same interpretation. It describes a significant result as the test set being worse off relative to the reference (training) scores, not as evidence that the distributions differ.

| Score | Labels needed? | Harmful direction | Pass to `adverse_shift` | When it helps |
|---|---:|---|---|---|
| Predicted risk | No | Higher risk | as-is | Flag a group that the model estimates to be riskier |
| Confidence (e.g. `LogitGap`) | No | Lower certainty | negate (`-score`) | Watch for less certain predictions before outcomes arrive |
| Outlier / atypicality | No | More unusual inputs | as-is | Find cases unlike those seen before |
| Prediction error (Brier, log loss) | Yes | Larger error | as-is | Check accuracy after outcomes arrive |
| Outcome of interest (higher is better) | No | Lower outcome | negate (`-score`) | Compare groups or batches on a real outcome |

Witnesses disagree, and both tell the truth. A shift can raise one score and not another. A prediction-error check can stay quiet while a confidence check alarms, because the two scores measure different notions of harm. Test the scores that match the decision you need to make.

## Next steps

- See [Compare outcomes](../tutorials/check-drug-efficacy.md) for a real measure.
- See [Monitor model scores](../tutorials/monitor-credit.md) for model predictions.
- See [Monitor a default CIF](../tutorials/monitor-default-cif.md) for tracking predicted default risk over time.
- See [Same data, different null](same-data-different-null.md) for a worked contrast with `rank_shift`.

## Reference

- Polyzotis, N. et al. (2019). *Data validation for machine learning.* Proc. MLSys 1:334–347.
