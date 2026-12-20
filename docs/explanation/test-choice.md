# Choose a test

An alert fires and the room reaches for a familiar test name. Stop. Name the decision first. Then choose the test that matches that decision — not the name you used last time.

--8<-- "snippets/test-choice-table.txt"

Answer two questions first:

1. **Do you have known outcomes?** With labels, you can compare two models on the same cases. Without labels, you can compare two score samples.
2. **Is the concern harm in one direction, or any difference?** A one-sided test asks about one direction: worse off, or better on the measure. A two-sided test asks whether the groups differ at all.

Two questions sort the whole toolbox. Replay the alert in your head: do you hold the known outcomes, or only the scores? Is one direction the harm you fear, or is any change news? The answers pick the test.

No labels? You stand between two groups. Use `rank_shift` to summarize rank separation with AUROC and test against an exchangeable-label permutation null. Use `adverse_shift` (the D-SOS test) for a score linked to a concern; higher values must mean more harm, and its one-sided test looks for a larger high-tail statistic.

Beware the familiar name. The same test name can hide a different null in another package. Match the null to your decision, not the name. See [`rank_shift`](../reference/rank-shift.md) for the contrast.

Labels in hand? Two models stand on the same cases. Use `auroc_difference` (DeLong's test) to compare overall ranking or `roc_curve_difference` (the Venkatraman-Begg test) to compare trade-offs across cutoffs. See [Paired AUROC versus shape](paired-auroc-vs-shape.md) for the difference.

Time and competing exits in the story? For right-censored competing-risks data, use `CIF.band` to build a simultaneous Aalen-Johansen confidence band for one cause. Call `band.gof_test(predicted)` to test whether a predicted cumulative incidence curve matches the observed curve over a grid of follow-up times. See [Monitor a default CIF](../tutorials/monitor-default-cif.md) for a confidence-band production monitoring workflow.

## Null hypotheses

| Test | Null in `samesame` | Other wording |
|---|---|---|
| `rank_shift` | Group labels are exchangeable across the pooled scores. | Equal distributions, a location shift, a zero median difference, or a rank probability of 0.5 |
| `adverse_shift` | The `candidate` sample is not substantively worse than the reference sample. The permutation null is group-label exchangeability, and the test uses a one-sided (`greater`) alternative. | D-SOS / R `dsos`: "not substantively worse"; not equality |
| `auroc_difference` | The two AUROC values are equal. | DeLong: a difference in AUC equal to zero |
| `roc_curve_difference` | The two ROC curves are identical at every operating point. | Venkatraman-Begg / pROC: the curves are perfectly superposed (pROC labels the comparison "difference in at least one ROC operating point") |
| `CIF.band(...).gof_test` | The observed cause-specific CIF equals the predicted CIF at every evaluated grid time. | Goodness of fit for a predicted cumulative incidence function; not equality of two observed curves |

Read the table as a cast list: each test plays a different character, even when the dialogue sounds alike. These wordings agree only under extra assumptions. State the null that the test uses.

One character breaks the pattern. `adverse_shift` (D-SOS) is the only test with a composite, one-sided null. A non-significant result means the data do not show a substantively worse `candidate` sample; equality is a different question.

## Choose the direction

`auroc_difference` and `rank_shift` let you choose a direction. Pick `greater` when only a higher candidate AUROC matters, `less` for the reverse, and `two-sided` when either direction matters. `adverse_shift` and `roc_curve_difference` fix the direction: both report `"greater"`. `CIF.band(...).gof_test` is two-sided and always reports `"two-sided"`.

Choose the direction before you see the result. Switching the direction after the test inflates the false-alarm rate.

## A score change does not always mean harm

The last trap waits at the end. An alert says the scores changed, not that people were worse off. Test a score that reflects the concern you want to catch. See [Benign vs harmful shift](benign-vs-harmful-shift.md) for examples, and [Same data, different null](same-data-different-null.md) for a worked contrast between a two-sided test of difference and a one-sided test of adverse shift.

## Next steps

- Start with the [Quickstart](../tutorials/quickstart.md).
- Run these credit-risk tutorials: [Monitor model scores](../tutorials/monitor-credit.md) → [Compare models](../tutorials/compare-scorers.md) → [Weight for common support](../tutorials/weight-for-common-support.md) → [Test with overlap weights](../tutorials/test-with-overlap-weights.md) → [Monitor a default CIF](../tutorials/monitor-default-cif.md) → [Catch overprediction](../tutorials/cif-overprediction.md) / [Catch underprediction](../tutorials/cif-underprediction.md).
- See [API: Testing](../reference/testing.md) for exact inputs and results.
- See the test pages for the calls and statistic names used by other software: [`rank_shift`](../reference/rank-shift.md), [`adverse_shift`](../reference/dsos.md), [`auroc_difference`](../reference/delong.md), [`roc_curve_difference`](../reference/venkatraman.md), and [`CIF.band`](../reference/cif-band.md).
