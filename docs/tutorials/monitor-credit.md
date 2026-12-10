# Tutorial: Monitor model scores

Imagine a lender's model starts seeing applicants from a new channel. Their predicted risk is higher. That could mean the applicants are riskier, the model's predictions are less accurate, or both. We check predicted risk and prediction error separately so a change in one is not mistaken for a change in the other.

## 1. Split the applications

--8<-- "snippets/heloc-sample.txt"

```python
--8<-- "code/credit/common_support_heloc.py:heloc-split"
```

Run the full script to create this split: `uv run docs/code/credit/common_support_heloc.py`.

## 2. Produce out-of-sample risk scores

Fit the model on the reference group and score the group under review with it.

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

Test the risk scores and prediction errors as separate questions. `Dsos` checks the high-value tail, not the mean.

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

    The mean predicted risk rose from 44% to 73%. The next tab checks whether prediction error moved with it.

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

The two checks can disagree. The predicted-risk check rejects the null of no adverse shift (`p = 0.0001`); the Brier-error check does not (`p = 1.0000`). The result is consistent with the first explanation: the model gives the new applicants higher risk scores, and their high-error tail does not show an adverse shift. It does not separate a riskier applicant pool from a change in how the model scores them, and it does not show that the model is equally accurate. See [`Dsos`](../reference/dsos.md) for the statistic and one-sided alternative.

Next, [compare models](compare-scorers.md) or [weight for common support](weight-for-common-support.md) when the groups have different mixes of applicants.
