# Tutorial: Compare models

Suppose you want to see how a full model compares with a single credit bureau score. This example uses the same credit-risk data as [Monitor model scores](monitor-credit.md).

## 1. Split the applications

--8<-- "snippets/heloc-sample.txt"

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-split"
```

Run the full script for the same split: `uv run docs/code/credit/compare_scorers_heloc.py`.

## 2. Prepare scores for the same cases

Train the full model on the reference group, then score the group under review. Compare those predictions with the bureau score on the same cases, in the same row order. A higher bureau score means lower risk, so the example negates it to match the label.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-risk-model"
```

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-bureau-score"
```

## 3. Compare the full model with the credit bureau score

- **Question:** Does the full model rank cases with the outcome better than the credit bureau score?
- **Candidate:** full model risk predictions.
- **Reference:** the credit bureau score, used as the benchmark model.

`DeLong` compares the two AUROC values. An AUROC is the probability that a score ranks a bad case above a good one, so a higher AUROC means better overall ranking. The example uses its asymptotic test and the `greater` alternative, which asks whether the model has the higher AUROC.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/compare_scorers_heloc.py:heloc-delong"
```

```text
DeLong, model vs bureau score: p-value 0.0000
AUROC: model=0.65, bureau score=0.54
```

The full model ranks these cases better than the bureau score alone.

`Venkatraman` compares the ROC curves across cutoffs, with within-case permutations. It asks whether the curves differ, not which of them is higher.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-venkatraman"
```

```text
Venkatraman, model vs bureau score: p-value 0.0002
```

The curves differ, so the two scores trade off differently at some cutoffs. The test does not say which score is better at every cutoff.

The two tests can disagree, and that is information, not a contradiction. `DeLong` asks about overall ranking. `Venkatraman` asks whether the curves differ at one or more operating points. See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) for what each comparison can establish.

Next, [weight for common support](weight-for-common-support.md) when the two groups have different mixes of applicants.
