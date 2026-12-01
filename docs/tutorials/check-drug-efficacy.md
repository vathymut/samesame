# Tutorial: Compare outcomes

**Purpose:** compare reported outcomes between two treatment groups.
**You need:** one outcome value for each person and a clear sense of which direction is worse.
**You learn:** compare the groups and check separately for movement toward worse outcomes.
**Prerequisites:** none. The example uses a relief scale where lower values are worse.

When a new treatment is introduced, you may want to know whether outcomes changed and whether more people had poor outcomes. This example compares two groups on a patient-reported relief scale. The tests answer separate questions; neither is an equivalence test or, by itself, an estimate of a causal treatment effect.

## Scenario

The data come from a published SAS case study. Patients reported relief on a scale from 4 to 16. Higher scores mean better relief. Bowl's mean relief score is lower than Armanaleg's, but a difference in means alone does not tell us how many patients had very low relief.

## 1. Load the data

The array contains 70 relief scores. The first 28 are from Armanaleg and the remaining 42 are from Bowl. We use Armanaleg as the reference group (`source`) and Bowl as the group under review (`target`).

```python
import numpy as np

datalines = (
  "9 14 13 8 10 5 11 9 12 10 9 11 8 11 "
  "4 8 11 16 12 10 9 10 13 12 11 13 9 4 "
  "7 14 8 4 10 11 7 7 13 8 8 13 10 9 "
  "12 9 11 10 12 7 8 5 10 7 13 12 13 11 "
  "7 12 10 11 10 8 6 9 11 8 5 11 10 8"
).split()
relief = np.array([float(s) for s in datalines])
armanaleg, bowl = relief[:28], relief[28:]  # source: standard, target: challenger
```

Higher relief is better, so lower scores point toward worse outcomes. `Dsos` expects higher numbers to mean more harm. Negate the relief scores before using it.

## 2. Run the tests

Run both checks on the same groups. `MannWhitneyU` compares the overall ordering of the relief scores. `Dsos` checks whether the group under review has moved toward the low-relief end.

```python
import numpy as np
import samesame as ss

test = ss.MannWhitneyU(armanaleg, bowl)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()

test = ss.Dsos(-armanaleg, -bowl)
test = test.set_permutation(seed=np.random.default_rng(12345))
harm = test()
```

## 3. Read the results

For the permutation reference distribution, the tests permute group labels while keeping the observed relief scores fixed. Under their null, the score distributions are equal, so group labels are exchangeable. This is a statistical reference, not a simulation of treatment assignment. The questions stay separate:

- **`MannWhitneyU` (`p = 0.25`)** tests whether the groups' rank probability differs from `0.5`. Its `statistic` is an AUROC: the probability that a value from `target` ranks above one from `source`, counting ties as half.
- **`Dsos` (`p = 0.15`)** uses a one-sided alternative to check for movement into the low-relief end. The result does not provide clear evidence against its permutation null.

These results do not show that the treatments are equivalent. The groups are small—28 and 42 patients—so the tests may have low power to detect differences. Read the results with that limitation in mind.

**Recap:** you compared the overall outcomes and checked separately for movement toward worse outcomes. The direction of the measure matters: lower relief meant more concern here.

## Next steps

1. Follow [Monitor model scores](monitor-credit.md) to check model predictions and outcomes.
2. See [Choose a test](../explanation/test-choice.md) to compare other questions and tests.
3. Use [Report a result](../how-to/report-a-result.md) to make the analysis reproducible.

--8<-- "snippets/abbreviations.txt"
