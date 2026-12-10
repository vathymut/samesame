# Tutorial: Compare outcomes

When two treatments are compared, you may care about more than the typical relief score: did more people report very little relief? This example uses a patient-reported scale from 4 to 16, where higher scores mean better relief. The tests compare the groups; they cannot show that treatment caused a difference.

## 1. Load the data

The array contains 70 relief scores. The first 28 are from Armanaleg and the remaining 42 are from Bowl. We use Armanaleg as the baseline (`reference`) and Bowl as the group under review (`candidate`).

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
armanaleg, bowl = relief[:28], relief[28:]  # reference: standard, candidate: under review
```

Higher relief is better, so lower scores point toward worse outcomes. `Dsos` expects higher numbers to mean more harm. Negate the relief scores before using it.

## 2. Run the tests

Run both checks on the same groups. `MannWhitneyU` compares the overall ordering of the relief scores. `Dsos` checks whether the group under review has moved toward the low-relief end.

```python
import samesame as ss

test = ss.MannWhitneyU(bowl, armanaleg)
shift = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(f"MannWhitneyU p-value: {shift.pvalue:.2f}")

test = ss.Dsos(-bowl, -armanaleg)
harm = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(f"Dsos p-value: {harm.pvalue:.2f}")
```

Expected output:

```text
MannWhitneyU p-value: 0.25
Dsos p-value: 0.15
```

## 3. Read the results

For these comparisons, the tests shuffle group labels while keeping scores fixed. This is a way to compare the observed groups, not a simulation of treatment assignment. The questions stay separate:

--8<-- "snippets/two-sample-permutation-null.txt"

- **`MannWhitneyU` (`p = 0.25`)** tests rank separation in either direction. These data give little evidence against exchangeable group labels.
- **`Dsos` (`p = 0.15`)** tests for movement into the low-relief tail. These data do not provide clear evidence against exchangeable group labels in the harmful direction.

Read `Dsos` as a noninferiority-style check, not a test of equality. It asks whether Bowl is worse off than Armanaleg. `p = 0.15` does not provide evidence of an adverse shift. The test sets no fixed margin; it compares the candidate tail with the reference distribution. The original analysis used a fixed two-unit margin. It reached a similar conclusion about mean relief; D-SOS does not test that margin:

> This suggests, as you’d hoped, that the efficacy of Bowl is not appreciably worse than that of Armanaleg—that is, the mean relief score for Bowl is at most 2 units less than that for Armanaleg.
>
> — Castelloe and Watts (2015), [Equivalence and Noninferiority Testing Using SAS/STAT Software](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf)

For a model-monitoring example, see [Monitor model scores](monitor-credit.md). See [API: Testing](../reference/testing.md) for the example environment and reproducibility settings.
