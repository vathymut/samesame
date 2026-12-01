# Tutorial: Monitor model scores

Imagine a lender's model starts seeing applicants from a new channel. Their predicted risk is higher. That could mean the applicants are riskier, the model's predictions are less accurate, or both. We check predicted risk and prediction error separately so a change in one is not mistaken for a change in the other.

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

The example uses a public credit-risk dataset. It divides applications at a risk-estimate value of 63: higher values form the reference group (`source`), and lower values form the group under review (`target`).

```python
--8<-- "code/credit/common_support_heloc.py:heloc-split"
```

Run the full script. The first run downloads the dataset; later runs use the cached copy.

```bash
uv run python docs/code/credit/common_support_heloc.py
```

The split gives 7,683 reference applications and 2,188 applications under review.

## 2. Produce out-of-sample risk scores

Fit the model on the reference group. Use out-of-bag predictions for its cases and the fitted model to score the group under review.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-risk-model"
```

Neither group is scored using predictions from a model trained on those same cases. This matters because scores from training cases can look too good. Check each output against the question it can answer.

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

Predicted risk is higher in the new group, but the error check does not show the same warning. Higher risk alone does not show that the model has become less accurate.

The key point: predicted risk and prediction error answer different questions. This example found higher risk estimates, but no matching rise in prediction errors.

Next, [compare models](compare-scorers.md) or [weight for common support](../how-to/weight-for-common-support.md) when the groups have different mixes of applicants.
