# Choose a test

Choose the test that matches the decision you need to make.

--8<-- "snippets/test-choice-table.txt"

For group comparisons, use `MannWhitneyU` to check whether values tend to rank higher in one group. Use `Dsos` when you have a score linked to a concern; higher values must mean more harm.

For two models on the same cases, use `DeLong` to compare overall ranking or `Venkatraman` to compare trade-offs across cutoffs. See [Paired AUROC versus shape](paired-auroc-vs-shape.md) for the difference.

## A score change does not always mean harm

An alert tells you that the scores changed, not whether people were worse off. Use a score that reflects the concern you want to catch. See [Benign vs harmful shift](benign-vs-harmful-shift.md) for examples.

## Next steps

Start with the [Quickstart](../tutorials/quickstart.md), then see [API: Testing](../reference/testing.md) for exact inputs and results.
