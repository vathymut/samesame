# Tutorial: Monitor model scores

You run monitoring for the lender. A new applicant channel opens overnight. The model's predicted risk jumps. Now the room splits — and everyone turns to you.

One side wants to roll the channel back today. The other side wants to know what actually moved. Did the applicants change? Did the model's errors change? Did both change? Acting on the score jump alone can punish the wrong thing. Ignoring the jump can miss a real problem.

This first monitoring check separates the scores from the errors. It gives the room evidence before anyone touches the model or credit policy.

**Decision:** should we investigate a score shift for this new applicant channel?

## 1. Split the applications

--8<-- "snippets/heloc-sample.txt"

The split fixes the two groups for this check and the tutorials that follow. `reference` is the established baseline; `candidate` is the group under review.

```python
--8<-- "code/credit/common_support_heloc.py:heloc-split"
```

Run the full script to create this split: `uv run python docs/code/credit/common_support_heloc.py`.

--8<-- "snippets/dataset-script-note.txt"

## 2. Produce out-of-sample risk scores

Use scores the model did not train on. Fit the forest on the reference group and score the candidate group with it; score the reference group out of bag so each applicant is scored by trees that did not see that applicant. In-sample scores can look too good.

```python
import numpy as np
import samesame as ss
from sklearn.ensemble import RandomForestClassifier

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

The rise from 44% to 73% is the alarm. It is not yet the verdict. The next question splits the alarm in two: is the rise concentrated in the harmful high-risk tail, or does it come with larger prediction errors?

## 3. Test scores

Test predicted risk and prediction error separately. `adverse_shift` (the D-SOS test) checks whether the candidate sample moved into the high-value tail, not whether the two samples are equal. Its one-sided permutation null assumes group labels are exchangeable across pooled scores with group sizes fixed.

=== "Predicted risk (no labels)"

    **Question:** Do the new applications move into the high-risk tail? Higher risk is the concern, so use the values as-is.

    ```python
    harm = ss.adverse_shift(
        candidate_risk,
        reference_risk,
        seed=np.random.default_rng(12345),
        n_permutations=9999,
    )
    print(f"Predicted-risk D-SOS p-value: {harm.pvalue:.4f}")
    ```

    ```text
    Predicted-risk D-SOS p-value: 0.0001
    ```

    The high-risk tail is larger in the candidate group. The next tab checks whether prediction error moved with it.

=== "Prediction error / Brier (labels required)"

    **Question:** Does the group under review move into the high-error tail? Higher error is the concern, so use the values as-is.

    The Brier score is the squared difference between a predicted probability and the known outcome. Larger values mean a larger prediction error.

    ```python
    brier_reference = (y_reference - reference_risk) ** 2
    brier_candidate = (y_candidate - candidate_risk) ** 2

    error_check = ss.adverse_shift(
        brier_candidate,
        brier_reference,
        seed=np.random.default_rng(12345),
        n_permutations=9999,
    )
    print(f"Brier-error D-SOS p-value: {error_check.pvalue:.4f}")
    ```

    ```text
    Brier-error D-SOS p-value: 1.0000
    ```

**What we learn:** scores moved; errors did not. The predicted-risk check finds evidence of an adverse shift (`p = 0.0001`). The high-error check does not (`p = 1.0000`). The result is consistent with scores moving higher for the new applicants without a corresponding high-error shift.

One question stays open: are these applicants riskier, or does the model score this mix differently? This check cannot tell. The next tutorials take that question apart. See [`adverse_shift`](../reference/dsos.md) for the statistic and one-sided alternative.

**Next decision:** once outcomes are known, which model ranks cases better? Continue with [Compare models](compare-scorers.md). If the concern is applicant mix, go to [Weight for common support](weight-for-common-support.md) and [Test with overlap weights](test-with-overlap-weights.md). To follow default risk over months on book, see [Monitor a default CIF](monitor-default-cif.md).
