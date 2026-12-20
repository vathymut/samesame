# Tutorial: Test with overlap weights

The alarm from [Monitor model scores](monitor-credit.md) still rings: the new channel's high-risk tail is larger. You carry the file into the next room. The lender now puts the alarm on trial, and you defend it with weights.

The charge: applicant mix explains the tail. The defense: riskier applicants explain it. Two weight sets from [Weight for common support](weight-for-common-support.md) — `weights_all` and `weights_no_bureau` — reweight applicants by how much each profile resembles the new channel. Run the tail test under each set. Watch which result survives contact with the mix adjustment.

**Decision:** which weighted result answers the applicant-mix question, and does the alert survive?

The scores come from [Monitor model scores](monitor-credit.md): `reference_risk` and `candidate_risk`, out-of-sample predictions for the same applicants. `candidate` is the group under review; `reference` is the baseline.

--8<-- "snippets/dataset-script-note.txt"

## 1. Run the tail test three ways

Start without weights, then add each set, so you can see what the weights do. `adverse_shift` asks whether the high-risk tail is larger in `candidate`; it takes `overlap_weights=`, which changes how much each applicant counts while leaving the scores fixed. The permutation null shuffles group labels while keeping weights fixed.

```python
import numpy as np
import samesame as ss

--8<-- "code/credit/common_support_heloc.py:heloc-test"
```

```text
Unweighted p-value: 0.0001
All features p-value: 0.0020
Excluding the bureau score p-value: 0.0001
```

## 2. Decide which result to trust

Dismiss the middle result first. It looks cautious (`p = 0.0020`). It is only tired.

The all-features weights do not answer the overlap question. The bureau score defined the split, so the classifier separates the groups from that column alone. The weights describe the split, not overlap. The candidate effective sample size falls from 2,188 to 22, so that larger p-value reflects the collapsed sample size, not usable overlap.

The third result can go to the jury. With the bureau score excluded, the weights keep a usable comparison group. In the overlap population, the high-risk tail is still larger in `candidate` (`p = 0.0001`). The difference survives adjustment for mix. The verdict: the alert stands after accounting for who applies now.

The weights are estimated and held fixed by the permutation. The p-value therefore describes score tails in the overlap population; weight-estimation uncertainty and unseen features remain outside it.

## What we learn {#recap}

- Overlap weights change influence, not the scores, so the test still compares score tails.
- The all-features weights collapse to an effective size of 22. The bureau-excluded weights do not.
- With the bureau score excluded, the alert survives (`p = 0.0001`) and the result applies to the overlap population.

**Next decision:** is the deployed model still right about default risk as loans age? Continue with [Monitor a default CIF](monitor-default-cif.md), where a 95% confidence band tracks the observed default curve over months on book. See [API: Weighting](../reference/weighting.md) for the formula, `shrinkage` options, and p-value caveat, and [Weight for common support](weight-for-common-support.md) for how the weights were built.
