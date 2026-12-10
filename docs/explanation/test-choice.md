# Choose a test

Choose the test that matches the decision you need to make, not just the name of a familiar test.

--8<-- "snippets/test-choice-table.txt"

Before you choose, answer two questions:

1. **Do you have known outcomes?** With labels, you can compare two models on the same cases. Without labels, you can compare two score samples.
2. **Is the concern harm in one direction, or any difference?** A one-sided test asks about one direction: worse off, or better on the measure. A two-sided test asks whether the groups differ at all.

For group comparisons, use `MannWhitneyU` to summarize rank separation with AUROC and test against an exchangeable-label permutation null. Use `Dsos` for a score linked to a concern; higher values must mean more harm, and its one-sided test looks for a larger high-tail statistic.

The same test name can hide a different null. Match the null to your decision, not the name. See [`MannWhitneyU`](../reference/mann-whitney-u.md) for the contrast.

For two models on the same cases, use `DeLong` to compare overall ranking or `Venkatraman` to compare trade-offs across cutoffs. See [Paired AUROC versus shape](paired-auroc-vs-shape.md) for the difference.

## Null hypotheses

The table lists the null each test uses and the wording other software uses.

| Test | Null in `samesame` | Other wording |
|---|---|---|
| `MannWhitneyU` | Group labels are exchangeable across the pooled scores. | Equal distributions, a location shift, a zero median difference, or a rank probability of 0.5 |
| `Dsos` | The `candidate` sample is not substantively worse than the reference sample. The permutation null is group-label exchangeability, and the test uses a one-sided (`greater`) alternative. | R `dsos`: "not substantively worse"; not equality |
| `DeLong` | The two AUROC values are equal. | A difference in AUC equal to zero |
| `Venkatraman` | The two ROC curves are identical at every operating point. | The curves are perfectly superposed (pROC labels the comparison "difference in at least one ROC operating point") |

These wordings agree only under extra assumptions. State the null that the test uses, not the null that another package uses.

`Dsos` is the only test with a composite, one-sided null. A non-significant result means the data do not show a substantively worse `candidate` sample. It does not mean the samples are equal.

## Choose the direction

`DeLong` is the only test that lets you choose a direction. Pick `greater` when only a higher candidate AUROC matters, `less` for the reverse, and `two-sided` when either direction matters. The other tests fix the direction: `MannWhitneyU` is two-sided, and `Dsos` and `Venkatraman` are one-sided in the harmful or larger-gap direction.

Choose the direction before you see the result. Switching the direction after the test inflates the false-alarm rate.

## A score change does not always mean harm

An alert tells you that the scores changed, not whether people were worse off. Use a score that reflects the concern you want to catch. See [Benign vs harmful shift](benign-vs-harmful-shift.md) for examples, and [Same data, different null](same-data-different-null.md) for a worked contrast between a two-sided test of difference and a one-sided test of adverse shift.

## Next steps

- Start with the [Quickstart](../tutorials/quickstart.md).
- See [API: Testing](../reference/testing.md) for exact inputs and results.
- See the test pages for the calls and statistic names used by other software: [`MannWhitneyU`](../reference/mann-whitney-u.md), [`Dsos`](../reference/dsos.md), [`DeLong`](../reference/delong.md), and [`Venkatraman`](../reference/venkatraman.md).
