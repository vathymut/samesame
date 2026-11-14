# Get started

This tutorial uses one score per observation to ask two questions: *did the
scores shift?* and *did target move toward the harmful tail?*

## Prerequisites

- Python 3.12+ with `numpy`, `scipy`, `scikit-learn`, and `samesame` installed.
- Basic familiarity with p-values. No classifier background needed; the
  tutorial explains why each row must be scored out of sample.

--8<-- "snippets/source-target.txt"

## Steps

### 1. Create source and target

Draw a reference sample (`source`) and a sample from the group under
review (`target`).

```python
import numpy as np
rng = np.random.default_rng(12345)
source = rng.normal(loc=0.0, scale=1.0, size=(400, 4))
target = rng.normal(loc=[0.7, 0.0, 0.0, 0.0], scale=1.0, size=(400, 4))
X = np.vstack([source, target])
labels = np.r_[np.zeros(len(source), dtype=int), np.ones(len(target), dtype=int)]
```

The first feature shifts between the groups; the other three do not. This
gives the classifier one clear signal to detect.

### 2. Score out of sample

Score each row out of sample: the model must not have seen that row during
fitting. In-sample scores can exaggerate discrimination.

Here, a domain classifier estimates `P(target|x)`, the chance a row
belongs to target. Its output shows how target-like each row looks.
For background on classifier-based two-sample tests, see
[In gentle praise of classifier tests](https://vathymut.org/posts/2022-01-22-in-gentle-praise-of-modern-tests/).

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict

domain_prob = cross_val_predict(
    HistGradientBoostingClassifier(random_state=12345),
    X, labels, cv=10, method="predict_proba",
)[:, 1]
```

??? note "Honest scores"
    --8<-- "snippets/out-of-sample-warning.txt"

### 3. Did the scores shift?

Test whether the domain-classifier probability discriminates between source and
target. The first feature shifts between groups, so expect clear discrimination:

```python
import samesame as ss
source_scores = domain_prob[labels == 0]
target_scores = domain_prob[labels == 1]
shift = ss.shift_pvalue(source=source_scores, target=target_scores, rng=rng)
print(f"Shift p-value: {shift:.4f}")  # → 0.0002
```

A small p-value means the observed rank differences would be unusual if source and
target labels were interchangeable. Here it reflects the
first-feature shift built into the example.

### 4. Did it get worse?

The domain-classifier probability `P(target|x)` only tells us the groups
differ — not whether outcomes got worse. To test for harm, pass a score tied to
your outcome — such as risk, error, confidence, or an outlier score — to
`harm_pvalue`.

`harm_pvalue` tests one-sided movement toward higher scores, so orient the
score from its meaning before testing (negate scores when lower values mean
more harm):

| Score | Requires labels? | Harmful direction | Pass to `harm_pvalue` | When it helps |
|-------|------------------|-------------------|-----------------------|---------------|
| Predicted risk | No | Higher risk | as-is | The output itself represents harm |
| Confidence (`LogitGap`) | No | Lower certainty | negate (`-score`) | Early warning before labels arrive |
| Outlier score (atypicality) | No | Higher atypicality | as-is | Flag unfamiliar inputs relative to source |
| Prediction error (Brier, log loss) | Yes | Larger error | as-is | Post-outcome accuracy check |

=== "Higher is worse (risk, error)"

    ```python
    rng = np.random.default_rng(12345)
    source_risk = rng.normal(loc=0.20, scale=0.07, size=400)
    target_risk = rng.normal(loc=0.28, scale=0.07, size=400)  # shift up: harmful
    harm = ss.harm_pvalue(source=source_risk, target=target_risk, rng=rng)
    print(f"Harm p={harm:.4f}")  # → 0.0001
    ```

=== "Lower is worse (confidence)"

    ```python
    rng = np.random.default_rng(12345)
    source_quality = rng.normal(loc=0.80, scale=0.07, size=400)
    target_quality = rng.normal(loc=0.72, scale=0.07, size=400)  # shift down: harmful
    harm = ss.harm_pvalue(source=-source_quality, target=-target_quality, rng=rng)
    print(f"Harm p={harm:.4f}")  # → 0.0001
    ```

## Recap

Run the two tests separately: `shift_pvalue` screens for rank-based
discrimination, `harm_pvalue` tests movement toward the harmful tail you
oriented before testing. Discrimination alone is not evidence of harm; see
[Benign vs harmful shift](../../explanation/benign-vs-harmful-shift.md) for how
the tests fit.

Next:

- [Is the new drug good enough?](../trials/check-drug-efficacy.md): the same test on 70 trial scores, with no model.
- [Monitor a credit model](../credit/monitor-credit.md): risk, confidence, and error on a HELOC book.
- [How the harm test works](../../explanation/harmful-shift-statistic.md): why the weighted AUC leans on the harmful tail.
