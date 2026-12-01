# Tutorial: Compare models

**Purpose:** compare a candidate model with the model already in use.
**You need:** known outcomes and predictions from both models for the same cases.
**You learn:** check which model ranks cases better, and whether their error trade-offs differ.
**Prerequisites:** none. This tutorial builds two sets of predictions for the same labeled cases.

Suppose you are deciding whether to replace a model. Compare both models on the same cases, with the same known outcomes. This example reuses the credit-risk data from [Monitor model scores](monitor-credit.md).

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

The example uses the same split as the monitoring tutorial: applications above a risk-estimate value of 63 are the reference group, and the remaining applications are under review.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-split"
```

Run the full script. The first run downloads HELOC 45554 into `~/scikit_learn_data`; reruns use the cache.

```bash
uv run python docs/code/credit/compare_scorers_heloc.py
```

Expect 7,683 reference applications and 2,188 applications under review. The 500-tree models take a few minutes to fit.

## 2. Score the same cases with both models

Both models must predict the same applications, in the same order, and use the same known outcomes. The tests match predictions to outcomes by position. Neither model should have trained on the cases being compared.

1. Train a full model using only the reference group.
2. Use it to predict outcomes for the group under review.
3. Train a second model without the feature used to make the split.
4. Use that model to predict the same cases.
5. Keep the split feature as a simple score baseline for another comparison.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-risk-model"
```

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-second-scorer"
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

`DeLong` compares the candidate and reference AUROC values: the probability that a randomly chosen case with the outcome receives a higher score than a case without it, counting ties as half. By default, it uses DeLong's asymptotic normal test with a paired covariance estimate. Set `alternative="greater"` to test for a higher candidate AUROC, `"less"` for a lower one, or `"two-sided"` for a difference in either direction. To use the permutation version, configure the test before calling it.

```python
test = ss.Venkatraman(y_ext, risk_ext, ref_ext)
test = test.set_permutation(seed=np.random.default_rng(12345))
win_shape = test()
```

On these cases, the full model has a higher AUROC than the feature-only baseline (0.65 versus 0.54; `DeLong`, `p < 0.0001`). The `Venkatraman` test also suggests their ROC curves differ (`p = 0.0002`). That result does not say which score is better at every cutoff.

## 4. Compare the full model with the model that omits the split feature

**Question:** Does including the feature used to form the groups change model performance?
**Candidate:** full model risk predictions.
**Reference:** predictions from the model without the split feature.

```python
test = ss.DeLong(y_target, target_risk, target_risk_nosplit)
tie_auc = test(alternative="two-sided")
```

```python
test = ss.Venkatraman(y_target, target_risk, target_risk_nosplit)
test = test.set_permutation(seed=np.random.default_rng(12345))
tie_shape = test()
```

The tests do not reject their respective null hypotheses for these cases. `DeLong` reports AUROC 0.65 for each model (`p = 0.64`), and `Venkatraman` reports `p = 0.87`. This does not prove equivalence; these data do not provide clear evidence of a difference.

**Recap:** compare models on the same cases. Use `DeLong` to ask whether one ranks outcomes better; use `Venkatraman` to ask whether their full trade-offs differ.

## Next steps

1. See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to understand the two comparisons.
2. Use [Report a result](../how-to/report-a-result.md) to record enough detail for a rerun.

--8<-- "snippets/abbreviations.txt"
