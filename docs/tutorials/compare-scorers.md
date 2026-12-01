# Tutorial: Compare models

**Purpose:** test whether a new model beats the model you use now.
**You need:** one label vector plus two scores per observation.
**You learn:** run `DeLong` for AUROC gap and `Venkatraman` for shape gap.
**Prerequisites:** none. This tutorial builds two scores for the same labeled observations and compares them as a pair.

You hold the same labels and two models that want the job. Both pairs run on HELOC target data, reusing the split at 63 from Monitor model scores.

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

1. Load the HELOC data.
2. Split at 63 on `ExternalRiskEstimate`.
3. Assign applications above 63 to `source`.
4. Assign the rest to `target`.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-split"
```

Run the full script. The first run downloads HELOC 45554 into `~/scikit_learn_data`; reruns use the cache.

```bash
uv run python docs/code/credit/compare_scorers_heloc.py
```

Expect 7,683 `source` and 2,188 `target` rows. The 500-tree forests take a few minutes.

## 2. Produce out-of-sample scores for target

Both models share the same `target` labels. Keep each score in the same row order as those labels; paired tests match values by position. Labels stay fixed during the test, and each score comes from a model that never saw `target` in training.

1. Train the full forest on `source` only.
2. Score `target` with that forest.
3. Train a second forest without the split feature.
4. Score `target` with that second forest.
5. Keep the single-feature score for a second check.

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-risk-model"
```

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-second-scorer"
```

## 3. Compare full forest against single feature

**Question:** Is the full forest AUROC higher than one feature?
**Candidate:** full forest risk.
**Reference:** negated `ExternalRiskEstimate`.

```python
import numpy as np
import samesame as ss

test = ss.DeLong(y_ext, risk_ext, ref_ext)
win_auc = test(alternative="greater")
```

Asymptotic `DeLong` runs directly. Choose `alternative` to state whether you expect the candidate to do better, do worse, or differ in either direction. Permutation tests need `.set_permutation(...)` before you call the holder.

```python
test = ss.Venkatraman(y_ext, risk_ext, ref_ext)
test = test.set_permutation(seed=np.random.default_rng(12345))
win_shape = test()
```

The full model wins clearly.
`DeLong` reports AUROC 0.65 against 0.54 with `p < 0.0001`.
`Venkatraman` reports `p = 0.0002`.
Both tests reject their nulls; ranking and shape agree here.

## 4. Compare full forest against no-split forest

**Question:** Does the split feature drive ranking?
**Candidate:** full forest risk.
**Reference:** no-split forest risk.

```python
test = ss.DeLong(y_target, target_risk, target_risk_nosplit)
tie_auc = test(alternative="two-sided")
```

```python
test = ss.Venkatraman(y_target, target_risk, target_risk_nosplit)
test = test.set_permutation(seed=np.random.default_rng(12345))
tie_shape = test()
```

The two models agree here.
`DeLong` reports AUROC 0.65 against 0.65 with `p = 0.64`.
`Venkatraman` reports `p = 0.87`.
Neither result supplies evidence against its null. The split feature adds no ranking edge on `target`.

**Recap:** you compared AUROC gap with `DeLong` and shape gap with `Venkatraman`. One pair differs. One pair agrees. One comparison never tells the full story.

## Next steps

1. Read [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md).
2. Run [Weight for common support](../how-to/weight-for-common-support.md).
3. Read [API Testing](../reference/testing.md).
4. Read [Report a result](../how-to/report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
