# Choose a test

**Purpose:** choose a test that answers the question you need to decide.
**Read this when:** you have data and are unsure which comparison fits your question.
**Prerequisites:** to check for harm, decide what outcome matters and what would count as worse.

A change in the data is a reason to ask a more specific question. Are values different between two groups? Is a measure tied to harm moving in the wrong direction? Or does a new model perform differently from the one already in use? These are separate questions, so choose the test that matches the decision.

## 1. Start with what you are comparing

```mermaid
graph TD
  A[What are you comparing?] -->|One value in two groups| B[Any difference or known concern?]
  A -->|Two models on the same cases| C[Better overall ranking or different trade-offs?]
  B -->|Any difference| D[MannWhitneyU]
  B -->|Known concern| E[Dsos]
  C -->|Better ranking| F[DeLong]
  C -->|Different trade-offs| G[Venkatraman]
```

--8<-- "snippets/test-choice-table.txt"

For group comparisons, use `MannWhitneyU` to check whether values in one group tend to rank higher or lower overall. Use `Dsos` when you have chosen a measure tied to harm and want to check its harmful direction.

For two models, use `DeLong` to compare how well they rank cases with a known outcome. Use `Venkatraman` to check whether their trade-offs differ across cutoffs. A cutoff is the point at which a model starts flagging a case. See [Paired AUROC versus shape](paired-auroc-vs-shape.md) for examples.

## 2. A change does not always mean harm

`MannWhitneyU` checks whether the ordering of values differs between groups. It does not tell you whether the change matters or whether people are worse off.

`Dsos` asks a narrower question: did the group under review move toward the part of the range you defined as harmful? Higher values must mean more harm. See [Benign vs harmful shift](benign-vs-harmful-shift.md) for choosing that direction and [How the harm test works](harmful-shift-statistic.md) for how the test focuses on the tail.

## 3. Better ranking is not the same as different trade-offs

`DeLong` compares the models' AUROC values, a summary of how well each model ranks cases with and without the outcome. Set `alternative="greater"` to test whether the candidate AUROC is higher, `"less"` to test whether it is lower, or `"two-sided"` to test for a difference in either direction.

`Venkatraman` compares the models' full ROC curves, which show their trade-offs at different cutoffs. Two models can have the same AUROC but different curves. A small p-value is evidence against the within-case exchangeability null (the model labels are interchangeable within each case), consistent with different curves; it does not say which model is better. See [DeLong](../reference/delong.md) for its available calculation methods.

## Next steps

1. Follow [Quickstart](../tutorials/quickstart.md) to run a first test.
2. Read [Fix common mistakes](../how-to/fix-common-mistakes.md) before interpreting a result.
3. See [API: Testing](../reference/testing.md) for inputs and result fields.

--8<-- "snippets/abbreviations.txt"
