# Choose a test

Choose the test that matches the decision you need to make.

--8<-- "snippets/test-choice-table.txt"

For group comparisons, use `MannWhitneyU` to summarize rank separation with AUROC and test against an exchangeable-label permutation null. Use `Dsos` for a score linked to a concern; higher values must mean more harm, and its one-sided test looks for a larger high-tail statistic.

The same test name can hide a different null: SciPy and Stata test equal distributions, R `stats` tests a location shift, and `samesame` tests label exchangeability. Match the null to your decision, not the name. See [Mann–Whitney](../reference/mann-whitney-u.md) for the contrast.

For two models on the same cases, use `DeLong` to compare overall ranking or `Venkatraman` to compare trade-offs across cutoffs. See [Paired AUROC versus shape](paired-auroc-vs-shape.md) for the difference.

## A score change does not always mean harm

An alert tells you that the scores changed, not whether people were worse off. Use a score that reflects the concern you want to catch. See [Benign vs harmful shift](benign-vs-harmful-shift.md) for examples.

## Next steps

- Start with the [Quickstart](../tutorials/quickstart.md).
- See [API: Testing](../reference/testing.md) for exact inputs and results.
- See [Terminology](../reference/terminology.md) for the names these tests use in other software.
