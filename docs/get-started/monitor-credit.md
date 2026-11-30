# Tutorial: Monitor model scores

**Purpose:** monitor a deployed model against a reference sample across risk, confidence, and error scores.
**You need:** features and labels for `source` and `target`, or the demo dataset.
**You learn:** select scores for separate questions, and separate shift from harm.
**Prerequisites:** read [Before you test](before-you-test.md) first. It defines orientation, out-of-sample scoring, and `seed`.

A shift alone does not prove harm. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for the split. A lender trains a model on lower-risk applicants. A new channel brings riskier applicants. Predicted risk rises. Accuracy on the new channel is unknown. The tutorial separates those questions.

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

1. Load the HELOC data.
2. Split at 63 on `ExternalRiskEstimate`.
3. Assign applications above 63 to `source`.
4. Assign the rest to `target`.

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-split"
```

## 2. Produce out-of-sample risk scores

1. Train the risk model on `source` only.
2. Use out-of-bag predictions for `source`.
3. Use held-out predictions for `target`.

```python
import numpy as np
import samesame as ss

--8<-- "examples/credit/common_support_heloc.py:heloc-risk-model"
```

`source_risk` is out-of-bag. `target_risk` is out-of-sample from the same source-trained model.

## 3. Test scores

Each score answers a separate question. Test each score separately. Follow the four holder steps in [Before you test](before-you-test.md).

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

    The result supplies no evidence of a confidence drop. `target` predictions are riskier and more confident. Higher confidence does not mean safer predictions.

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

Predicted risk remains higher in `target`. Confidence and error show no harm signal for the selected scores.

**Recap:** you tested three scores as three questions. Risk moved. Confidence and error did not.

## Next steps

1. Run [Compare scorers](compare-scorers.md).
2. Run [Weight for common support](../examples/weight-for-common-support.md).
3. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
