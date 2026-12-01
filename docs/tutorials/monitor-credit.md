# Tutorial: Monitor model scores

**Purpose:** investigate why a deployed model's predictions changed.
**You need:** model features and outcomes for two groups, or the demo dataset used here.
**You learn:** check predicted risk, confidence, and error as separate warning signs.
**Prerequisites:** none. The tutorial loads a demo dataset and explains how to score cases the model did not train on.

Imagine a lender's model starts seeing applicants from a new channel. Their predicted risk is higher. Does that mean the new applicants are riskier, or is the model making worse predictions? It could be either—or both. We check different model outputs separately so that one alert does not answer the wrong question.

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

The example uses a public credit-risk dataset. It divides applications at a risk-estimate value of 63: higher values form the reference group (`source`), and lower values form the group under review (`target`).

```python
--8<-- "code/credit/common_support_heloc.py:heloc-split"
```

Run the full script. The first run downloads HELOC 45554 into `~/scikit_learn_data`; reruns use the cache.

```bash
uv run python docs/code/credit/common_support_heloc.py
```

Expect 7,683 reference applications and 2,188 applications under review. The two 500-tree models take a few minutes to fit. For a quick run without a download, see [Test synthetic shift](synthetic-shift.md).

## 2. Produce out-of-sample risk scores

1. Train the risk model using only the reference group.
2. For that group, use each tree's predictions for cases it left out of training.
3. For the group under review, use predictions from the model trained on the reference group.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-risk-model"
```

Neither group is scored using predictions from a model trained on those same cases. This matters because a model can look more accurate on cases it has already seen. Now check each output against the question it can answer.

## 3. Test scores

Each output is a separate warning sign. Check them one at a time, and decide what would count as worse before running a test.

=== "Predicted risk (no labels)"

    **Question:** Do the new applications have higher predicted risk? Higher risk is the concern here, so use the values as-is.

    ```python
    test = ss.Dsos(source_risk, target_risk)
    test = test.set_permutation(seed=np.random.default_rng(12345))
    harm = test()
    ```

    The sample mean predicted risk rises from 44% in the reference group to 73% in the group under review. This is a risk warning, not proof that the model is less accurate.

=== "Confidence / LogitGap (no labels)"

    **Question:** Is the model less confident about its predictions? Lower confidence is the concern, so reverse the sign before testing.

    `LogitGap` summarizes how far the most likely class is from the alternatives. A smaller gap means the model is less certain.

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

    Risk asks, “How risky does the model think this applicant is?” Confidence asks, “How sure is it?” The new group has both higher predicted risk and higher confidence. This test finds no evidence of a confidence drop.

=== "Prediction error / Brier (labels required)"

    **Question:** Is the model making larger errors? Higher error is the concern, so use the values as-is.

    The Brier score is the squared difference between a predicted probability and the known outcome. Larger values mean a larger prediction error.

    ```python
    brier_source = (y_source - source_risk) ** 2
    brier_target = (y_target - target_risk) ** 2

    test = ss.Dsos(brier_source, brier_target)
    test = test.set_permutation(seed=np.random.default_rng(12345))
    harm = test()
    ```

    This test finds no evidence of higher error in this split. Predicted risk rises without a matching rise in prediction error.

Predicted risk is higher in the new group, but the confidence and error checks do not show the same warning. Higher risk may reflect a riskier group rather than a model that has become less accurate.

**Recap:** higher predicted risk, lower confidence, and larger prediction errors are different warning signs. This example found higher risk estimates, but no matching rise in error.

## Next steps

1. Follow [Compare models](compare-scorers.md) to compare two models on the same cases.
2. See [Weight for common support](../how-to/weight-for-common-support.md) when the groups have different mixes of applicants.
3. Use [Report a result](../how-to/report-a-result.md) to record a repeatable analysis.

--8<-- "snippets/abbreviations.txt"
