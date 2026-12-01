# Tutorial: Compare models

Suppose you want to see how a full model compares with a simple feature score. This example uses the same credit-risk data as [Monitor model scores](monitor-credit.md).

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

The example uses the same split as the monitoring tutorial: applications above a risk-estimate value of 63 are the reference group, and the remaining applications are under review.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-split"
```

Run the full script. The first run downloads the dataset; later runs use the cached copy.

```bash
uv run python docs/code/credit/compare_scorers_heloc.py
```

The split gives 7,683 reference applications and 2,188 applications under review.

## 2. Prepare scores for the same cases

Train the full model using only the reference group, then score the group under review. Compare those predictions with the reversed split feature on the same cases with known outcomes; inputs are matched by row position.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-risk-model"
```

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-feature-baseline"
```

## 3. Compare the full model with the feature-only baseline

**Question:** Does the full model rank cases with the outcome better than the reversed split-feature score?
**Candidate:** full model risk predictions.
**Reference:** the reversed `ExternalRiskEstimate` score, not a fitted model.

```python
import numpy as np
import samesame as ss

test = ss.DeLong(y_ext, risk_ext, ref_ext)
win_auc = test(alternative="greater")
```

`DeLong` compares the scores' overall ranking of cases with and without the outcome. By default, it uses an asymptotic test. Set `alternative="greater"` to test whether the candidate ranks better, `"less"` if it ranks worse, or `"two-sided"` for either direction. To use permutations, construct the test with `inference="permutation"` and configure it with `.set_permutation(...)`.

```python
test = ss.Venkatraman(y_ext, risk_ext, ref_ext)
test = test.set_permutation(seed=np.random.default_rng(12345))
win_shape = test()
```

On these cases, the full model has a higher AUROC than the feature-only baseline (0.65 versus 0.54; `DeLong`, `p < 0.0001`). The `Venkatraman` test also finds that their curves differ (`p = 0.0002`), but does not say which score is better at every cutoff.

Use [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to choose between the ranking and curve comparisons.
