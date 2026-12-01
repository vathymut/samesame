# Choose a test

**Purpose:** match the test to the question.
**Read this when:** you hold a score and need the right null.
**Prerequisites:** choose a score for the outcome you care about. If you plan to use `Dsos`, first define which direction means harm; see [Benign vs harmful shift](benign-vs-harmful-shift.md).

A shift alarm invites the next question. The monitoring question is narrower. It asks whether an outcome-tied score moves toward harm, or whether a new model beats the model you use now. One test never answers both at once. Follow the chart below to the right null.

## 1. What each test asks

```mermaid
graph TD
  A[One score or two models?] -->|One score| B[Harm direction defined?]
  A -->|Two models| C[Rank win or shape?]
  B -->|Yes| D[Dsos]
  B -->|No| E[MannWhitneyU]
  C -->|Rank win| F[DeLong]
  C -->|Shape| G[Venkatraman]
```

--8<-- "snippets/test-choice-table.txt"

Sample tests ask about shift or harm for one score. Paired tests ask about rank win or shape change for two models. Read [Paired AUROC versus shape](paired-auroc-vs-shape.md) for AUROC gap and shape gap.

## 2. Why shift screening differs from harm testing

`MannWhitneyU` screens for rank-based shift. It asks whether target-over-source AUROC differs from 0.5. It does not ask about harm.

`Dsos` tests one-sided harm. It asks whether the tail moved toward higher scores. Orient the score first, then test. Read [Benign vs harmful shift](benign-vs-harmful-shift.md) for the split. Read [How the harm test works](harmful-shift-statistic.md) for the statistic.

## 3. Why AUROC gap differs from shape gap

`DeLong` compares two AUROC values. It names the better model through `alternative`. `Venkatraman` compares two full ROC curves. It flags any shape difference. It does not name the better model.

Equal AUROC values do not mean identical curves. Crossing curves can tie on AUROC and still differ in shape. Do not read a small `Venkatraman` p-value as higher AUROC. That reading mistakes shape for rank.

See [DeLong](../reference/delong.md) for asymptotic versus permutation. Choose the null first. The p-value follows.

## Next steps

1. Run [Quickstart](../tutorials/quickstart.md) for the four holder steps.
2. Read [API Testing](../reference/testing.md) for contracts.
3. Read [Fix common mistakes](../how-to/fix-common-mistakes.md) before you publish a result.

--8<-- "snippets/abbreviations.txt"
