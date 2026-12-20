# Tutorial: Compare models

You waited for the outcomes. They arrive. The argument changes.

The scores moved in the last tutorial. Now the lender must judge the model itself. Two scorers stand on the same applicants: the full credit-risk model, and a single credit bureau score. Each scored the same cases. Each claims to know who defaults. Only one question matters at the decision table: which scorer ranks the cases with the outcome better?

This tutorial runs that contest on the same HELOC applications from [Monitor model scores](monitor-credit.md). It asks the contest twice, because "better" hides two meanings.

**Decision:** should the lender trust the full model over the bureau benchmark?

## 1. Split the applications

--8<-- "snippets/heloc-sample.txt"

```python
--8<-- "code/credit/compare_scorers_heloc.py:heloc-split"
```

Run the full script for the same split: `uv run python docs/code/credit/compare_scorers_heloc.py`.

--8<-- "snippets/dataset-script-note.txt"

## 2. Prepare scores for the same cases

Train on the reference group, score the group under review, and compare with the bureau score on the same cases in the same row order. `known` keeps only candidate cases with a bureau score, so both models are judged on the same applicants. A higher bureau score means lower risk, so the example negates it; higher values then mean higher risk, like the model's predictions.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier

--8<-- "code/credit/compare_scorers_heloc.py:heloc-risk-model"

--8<-- "code/credit/compare_scorers_heloc.py:heloc-bureau-score"
```

## 3. Compare the full model with the credit bureau score

- **Question:** Does the full model rank cases with the outcome better than the credit bureau score?
- **Candidate:** full model risk predictions.
- **Reference:** the credit bureau score, used as the benchmark model.

### Round one: does the full model rank cases better overall? {#does-the-full-model-rank-cases-better-overall}

`auroc_difference` (DeLong's test) compares two AUROCs on the same cases. An AUROC is the probability that a score ranks a case labeled 1 (bad) above one labeled 0 (good), so higher means better overall ranking. The example uses the asymptotic test and the `greater` alternative: does the model have the higher AUROC? DeLong accounts for the correlation between AUROCs from the same cases.

```python
import numpy as np
import samesame as ss
from sklearn.metrics import roc_auc_score

--8<-- "code/credit/compare_scorers_heloc.py:heloc-delong"
```

```text
auroc_difference, model vs bureau score: p-value 0.0000
AUROC: model=0.65, bureau score=0.54
```

Round one goes to the full model. On these cases, it ranks better than the bureau score alone: AUROC `0.65` against `0.54`, p-value `0.0000` for `greater`. The win is clear. It is not the whole story.

### Round two: do the models make different trade-offs across cutoffs? {#do-the-models-make-different-trade-offs-across-cutoffs}

`roc_curve_difference` (the Venkatraman-Begg test) compares ROC curves across rank thresholds with within-case permutations that swap the two predictions for each case. It asks whether the curves differ at one or more operating points, not which model has the higher AUROC or better curve overall.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/compare_scorers_heloc.py:heloc-venkatraman"
```

```text
roc_curve_difference, model vs bureau score: p-value 0.0002
```

Round two goes to neither scorer. The curves differ (`p = 0.0002`), so the two scores trade off differently at some cutoffs. The test does not say which score is better at every cutoff. It says the trade-offs are not the same.

**What we learn:** the full model wins the contest overall, and still loses the claim that the two scorers behave alike. Both answers stand, because they answer different questions. `auroc_difference` asks about overall ranking. `roc_curve_difference` asks whether the curves differ at one or more operating points. Pick the test that matches the decision in front of you. See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md).

**Next decision:** does the score difference survive after adjusting for who applies? Check the applicant mix with [Weight for common support](weight-for-common-support.md) and [Test with overlap weights](test-with-overlap-weights.md). To follow default risk over months on book, continue to [Monitor a default CIF](monitor-default-cif.md).
