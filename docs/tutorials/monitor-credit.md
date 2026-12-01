# Tutorial: Monitor model scores

**Purpose:** monitor a deployed model against a reference sample across risk, confidence, and error scores.
**You need:** features and labels for `source` and `target`, or the demo dataset.
**You learn:** select scores for separate questions, and separate shift from harm.
**Prerequisites:** none. This tutorial loads a demo dataset and shows how to keep each model score out of sample.

Picture a lender whose model learned on low-risk applicants. A new channel brings riskier applicants. Predicted risk rises — but is the pool riskier, the model less accurate on it, or both? Separate those questions so one alarm does not mislead you. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for the split.

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

1. Load the HELOC data.
2. Split at 63 on `ExternalRiskEstimate`.
3. Assign applications above 63 to `source`.
4. Assign the rest to `target`.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-split"
```

Run the full script. The first run downloads HELOC 45554 into `~/scikit_learn_data`; reruns use the cache.

```bash
uv run python docs/code/credit/common_support_heloc.py
```

Expect 7,683 `source` and 2,188 `target` rows. The 500-tree forests take a few minutes. For an offline run, see [Test synthetic shift](synthetic-shift.md). It uses `numpy` only.

## 2. Produce out-of-sample risk scores

1. Train the risk model on `source` only.
2. Use out-of-bag predictions for `source`.
3. Use held-out predictions for `target`.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-risk-model"
```

Both stay out of sample. `source_risk` uses out-of-bag predictions. `target_risk` uses held-out predictions from the same source-trained model. Now ask each score its own question.

## 3. Test scores

Each score answers a separate question, so test each one on its own. The scoring steps above keep predictions out of sample. In each tab, use the score's meaning to decide its harmful direction before building the holder.

=== "Predicted risk (no labels)"

    **Question:** Is the new portfolio riskier? Higher risk marks more harm. Pass scores as-is.

    ```python
    test = ss.Dsos(source_risk, target_risk)
    test = test.set_permutation(seed=np.random.default_rng(12345))
    harm = test()
    ```

    The result supplies evidence of movement toward higher risk. Mean predicted risk rises from 44% in `source` to 73% in `target`.

=== "Confidence / LogitGap (no labels)"

    **Question:** Is the model less confident? Lower confidence marks more harm. Negate the scores.

    ```python
    from scipy.special import logit


    def logit_gap(probabilities: np.ndarray) -> np.ndarray:
        logits = logit(np.clip(probabilities, 1e-6, 1.0 - 1e-6))
        top = logits.max(axis=1)
        return top - (logits.sum(axis=1) - top) / (logits.shape[1] - 1)


    source_conf = logit_gap(rf_bad.oob_decision_function_)
    target_conf = logit_gap(rf_bad.predict_proba(X_target))

    test = ss.Dsos(-source_conf, -target_conf)
    test = test.set_permutation(seed=np.random.default_rng(12345))
    harm = test()
    ```

    Risk asks, "How risky does the model think this applicant is?" Confidence asks, "How sure is the model?" `target` predictions are riskier and more confident. The result supplies no evidence of a confidence drop.

=== "Prediction error / Brier (labels required)"

    **Question:** Is the model more wrong? Higher error marks more harm. Pass scores as-is.

    ```python
    brier_source = (y_source - source_risk) ** 2
    brier_target = (y_target - target_risk) ** 2

    test = ss.Dsos(brier_source, brier_target)
    test = test.set_permutation(seed=np.random.default_rng(12345))
    harm = test()
    ```

    The result supplies no evidence of higher error on this split. Predicted risk rises without a matching error rise.

So risk runs higher in `target`. Confidence and error show no harm signal. Read risk as harm, and the rest as reassurance.

**Recap:** you tested three scores as three questions. Risk moved. Confidence and error did not. One alarm never proves harm.

## Next steps

1. Run [Compare models](compare-scorers.md).
2. Run [Weight for common support](../how-to/weight-for-common-support.md).
3. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
4. Read [Report a result](../how-to/report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
