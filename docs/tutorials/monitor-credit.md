# Tutorial: Monitor model scores

Imagine a lender's model starts seeing applicants from a new channel. Their predicted risk is higher. That could mean the applicants are riskier, the model's predictions are less accurate, or both. We check predicted risk and prediction error separately so a change in one is not mistaken for a change in the other.

## 1. Load data and create the split

--8<-- "snippets/heloc-sample.txt"

The example uses a public credit-risk dataset. It divides applications at a risk-estimate value of 63: higher values form the baseline (`reference`), and lower values form the group under review (`candidate`).

```python
--8<-- "code/credit/common_support_heloc.py:heloc-split"
```

From the repository root, run the full script to download the data and create the split. Later runs use the cached copy.

```bash
uv run --with liac-arff python docs/code/credit/common_support_heloc.py
```

The split gives 7,683 reference applications and 2,188 applications under review.

## 2. Produce out-of-sample risk scores

Fit the model on the reference group. Use out-of-bag predictions for its cases and the fitted model to score the group under review.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-risk-model"
```

```python
print(
    f"Mean predicted risk: reference={reference_risk.mean():.0%}, "
    f"candidate={candidate_risk.mean():.0%}"
)
```

```text
Mean predicted risk: reference=44%, candidate=73%
```

These scores are out of sample: no case is scored by a model trained on that case. In-sample scores can look too good.

## 3. Test scores

Test the risk scores and prediction errors as separate questions. `Dsos` checks the high-value tail, not the mean. Decide what would count as worse before running each test.

=== "Predicted risk (no labels)"

    **Question:** Do the new applications move into the high-risk tail? Higher risk is the concern, so use the values as-is.

    ```python
    test = ss.Dsos(candidate_risk, reference_risk)
    harm = test.permutation(
        seed=np.random.default_rng(12345),
        n_permutations=9999
    )
    print(f"Predicted-risk D-SOS p-value: {harm.pvalue:.4f}")
    ```

    ```text
    Predicted-risk D-SOS p-value: 0.0001
    ```

    The sample mean predicted risk rises from 44% in the reference group to 73% in the group under review. This is a descriptive score difference, not proof that the model is less accurate.

=== "Prediction error / Brier (labels required)"

    **Question:** Does the group under review move into the high-error tail? Higher error is the concern, so use the values as-is.

    The Brier score is the squared difference between a predicted probability and the known outcome. Larger values mean a larger prediction error.

    ```python
    brier_reference = (y_reference - reference_risk) ** 2
    brier_candidate = (y_candidate - candidate_risk) ** 2

    test = ss.Dsos(brier_candidate, brier_reference)
    error_check = test.permutation(
        seed=np.random.default_rng(12345),
        n_permutations=9999
    )
    print(f"Brier-error D-SOS p-value: {error_check.pvalue:.4f}")
    ```

    ```text
    Brier-error D-SOS p-value: 1.0000
    ```

Compare each p-value with a decision rule chosen before testing. A p-value that does not cross that rule does not establish equal error or unchanged accuracy. See [`Dsos`](../reference/dsos.md) for the statistic and one-sided alternative.

Next, [compare models](compare-scorers.md) or [weight for common support](../how-to/weight-for-common-support.md) when the groups have different mixes of applicants.
