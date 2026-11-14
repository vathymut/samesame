# Monitor a credit model

A score shift alone does not tell you whether outcomes got worse. Picture a lender whose model learned on low-risk applicants. A new partner channel or a changing market brings in riskier applicants. The model keeps scoring. Predicted risk rises — but is the pool riskier, the model less accurate on it, or both?

## The dataset

HELOC means **home equity line of credit**: a revolving credit line secured by
the borrower's home. This FICO Explainable AI Challenge dataset holds
anonymized credit-bureau features. It also records whether an account went
90 days past due, or worse, in its first 24 months.

The model estimates each applicant's chance of that outcome (**default
probability**). A group's mean predicted chance is its **model-implied
bad rate**.
The example loads 9,871 applications from [OpenML](https://openml.org/search?type=data&sort=runs&id=45554&status=active)
(`data_id=45554`) with `fetch_openml`.

## The split

We split applications at **63** on `ExternalRiskEstimate`, following Gardner
et al. (2023). Higher values mark safer applicants. Here `source` is the
lower-risk reference sample the model trained on; `target` is a simulated
deployment of higher-risk applicants:

- **Source:** 7,683 applications above 63, the low-risk book, with a 43.5% observed bad rate.
- **Target:** 2,188 applications not above 63 — including 10 with a missing `ExternalRiskEstimate` — the riskier book, with an 81.9% observed bad rate.

The code below creates these source and target samples:

```python
--8<-- "examples/credit/common_support_heloc.py:heloc-split"
```

## Scores

With source and target set, compare three scores: predicted risk, model
confidence (`LogitGap`), and prediction error (Brier). They answer different
questions and arrive at different times — see the
[score table in Get started](../tutorials/get-started.md#4-did-it-get-worse).
`source_risk` below is the out-of-bag source score and `target_risk` is the
out-of-sample target score, both from the same source-trained model:

```python
import samesame as ss

--8<-- "examples/credit/common_support_heloc.py:heloc-risk-model"
```

=== "Risk, no labels needed"

    Start with predicted risk when the model output already represents harm. `P(default)` is tied to the outcome directly: larger means more harm.

    ```python
    harm = ss.harm_pvalue(
        source=source_risk, target=target_risk,
        rng=np.random.default_rng(12345),
    )
    print(f"Harm p-value: {harm:.4f}")   # → 0.0001
    ```

    The test finds evidence of movement toward higher risk. Mean predicted
    risk (the model-implied bad rate) rises from about 44% in source to 73% in
    target.

=== "Confidence score, no labels needed"

    [`LogitGap`](https://openreview.net/forum?id=FLdLPUqnsP) (Liang et al., 2025)
    measures how clearly the model favors one class over the other. A large gap
    means high confidence; a small gap means the model is undecided. Lower
    confidence is the harmful direction here, so negate the confidence scores
    before calling `harm_pvalue`.

    ```python
    from scipy.special import logit


    def logit_gap(probabilities: np.ndarray) -> np.ndarray:
        logits = logit(np.clip(probabilities, 1e-6, 1.0 - 1e-6))
        top = logits.max(axis=1)
        return top - (logits.sum(axis=1) - top) / (logits.shape[1] - 1)


    source_conf = logit_gap(rf_bad.oob_decision_function_)
    target_conf = logit_gap(rf_bad.predict_proba(X_target))

    harm = ss.harm_pvalue(
        source=-source_conf, target=-target_conf,  # lower confidence = harm
        rng=np.random.default_rng(12345),
    )
    print(f"Harm p-value: {harm:.4f}")  # → 1.0000
    ```

    Default probability and confidence answer different questions. The first asks,
    "How risky does the model think this applicant is?" `LogitGap` asks, "How
    sure is the model?" Target predictions are both riskier and more confident.
    The test finds no evidence of a harmful confidence drop: higher confidence
    alone does not mean safer predictions.

=== "Prediction error, labels needed"

    Once labels arrive, prediction error (Brier) gives the post-outcome check.
    It uses the same split and source-trained model as the other scores. Now
    that labels are available, each prediction's error can be measured directly.

    ```python
    brier_source = (y_source - source_risk) ** 2
    brier_target = (y_target - target_risk) ** 2

    harm = ss.harm_pvalue(
        source=brier_source, target=brier_target,
        rng=np.random.default_rng(12345),
    )
    print(f"Harm p-value: {harm:.4f}")  # → 1.0000
    ```

    Brier score asks whether those probabilities were accurate once outcomes
    arrived. With `p=1.0000`, there is no evidence of a harmful error
    increase: predicted risk runs higher on this split, but errors do not.

## Wrap up

Predicted risk runs higher in target, while these tests find no evidence of
lower confidence or higher prediction error. The split is riskier on purpose:
it shows how each score responds, not why risk differs, and it cannot certify
model quality.

To test whether that predicted-risk jump is driven only by applications outside
the shared region of feature space, continue to
[Weight for common support](weight-for-common-support.md). The concepts
behind the weighting are in
[Common-support weighting](../../explanation/common-support-weighting.md).
