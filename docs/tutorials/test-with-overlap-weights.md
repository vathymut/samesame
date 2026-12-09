# Tutorial: Test with overlap weights

You have two weight sets from the [previous tutorial](weight-for-common-support.md), `weights_all` and `weights_no_bureau`. Each says how much an applicant's profile resembles the new channel. Now run the test three ways and see which result you can trust.

The scores come from [Monitor model scores](monitor-credit.md): `reference_risk` and `candidate_risk`, out-of-sample predictions for the same applicants. `candidate` is the group under review; `reference` is the baseline.

## 1. Run the tail test three ways

Start without weights, then add each set, so you can see what the weights do. `Dsos` accepts `overlap_weights=` in the constructor: the weights change how much each applicant counts, and the scores stay the same.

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

The all-features result does not answer the overlap question. The bureau score defined the split, so the classifier separates the groups from that column alone. The weights describe the split, not overlap, and the candidate effective sample size falls from 2,188 to 22. A larger p-value from that collapse is not reassurance.

With the bureau score excluded, the answer is usable. In the overlap population, the high-risk tail is still larger in `candidate` (`p = 0.0001`). The difference survives the adjustment for mix, so the alert stands after accounting for who applies now.

The weights are estimated, not known. The permutation keeps them fixed while it moves labels. The p-value therefore leaves out the uncertainty of the estimate and does not adjust for features the classifier never saw. It speaks to score tails in the overlap population, not average risk in the full population.

## Recap

- Overlap weights change influence, not the scores, so the test still compares score tails.
- The all-features weights collapse. The bureau-excluded weights do not.
- With the bureau score excluded, the difference survived (`p = 0.0001`).

See [API: Weighting](../reference/weighting.md) for the formula, the `shrinkage` options, and the p-value caveat. See [Weight for common support](weight-for-common-support.md) for how the weights were built.
