# Tutorial: Compare outcomes

**Purpose:** check whether challenger outcomes are worse than reference outcomes.
**You need:** one number per person in `source` and `target`, plus a harmful direction.
**You learn:** run `MannWhitneyU` and `Dsos`, orient an outcome, read the results.
**Prerequisites:** none. This example uses a lower-is-better outcome to show how to set a harm direction.

A new treatment must show that patients are not worse off. Imagine two groups and one relief scale: did outcomes move toward harm? `Dsos` tests movement into worse outcomes without a preset margin.

## Scenario

The data compare Bowl against Armanaleg from the SAS case study. Patients report relief on a 4-16 scale. Higher relief means better outcome. Bowl averages lower than Armanaleg, but a mean gap alone does not prove a low-relief tail.

## 1. Load the data

1. Copy the 70 scores into an array.
2. Assign the first 28 scores to Armanaleg.
3. Assign the remaining 42 scores to Bowl.
4. Treat Armanaleg as `source`.
5. Treat Bowl as `target`.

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

Higher relief is better, so lower scores mean more harm. Negate the scores before you call `Dsos`; the test expects higher values to mark harm.

## 2. Run the tests

The shift screen and harm test ask different questions. Run both on the same groups: `MannWhitneyU` checks the full score range, while `Dsos` tests movement toward the harmful low-relief tail.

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

Both tests shuffle labels under the null of interchangeability. The two questions stay separate:

- **`MannWhitneyU` (`p = 0.25`)** asks about rank-based shift across the full scale. The result supplies no evidence against the null. The `statistic` holds the target-over-source AUROC.
- **`Dsos` (`p = 0.15`)** asks about movement into the low-relief tail. The test weights rare thresholds more. The result supplies no evidence of harm.

Neither result supplies evidence against the null. The sample holds 28 against 42 patients, so detection power stays low. Small samples need humble reading.

**Recap:** you oriented the outcome, ran shift and harm tests, and read each p-value in its direction. One score, two questions, no shortcuts.

## Next steps

1. Run [Monitor model scores](monitor-credit.md).
2. Run [Compare models](compare-scorers.md).
3. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
4. Read [Report a result](../how-to/report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
