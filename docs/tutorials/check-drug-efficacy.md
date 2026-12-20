# Tutorial: Compare outcomes

You open the trial report. Two treatments. Seventy patients. One average can hide the patient who got almost no relief.

That patient is the story here. If the new treatment leaves more patients at the low end, the average may still look fine. This example uses 70 patient-reported relief scores on a scale from 4 to 16. Higher scores mean better relief. It applies the same two questions as the Quickstart, now to outcomes people actually reported.

**Decision:** is the treatment under review worse off where it matters — at the low-relief end?

## 1. Load the data

The first 28 scores are from Armanaleg and the remaining 42 are from Bowl. Use Armanaleg as the baseline (`reference`) and Bowl as the group under review (`candidate`).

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

Higher relief is better, so lower scores point toward worse outcomes. `adverse_shift` expects higher numbers to mean more harm, so negate the relief scores before using it.

## 2. Run the tests

Run both checks on the same groups. First ask the blunt question: does the overall ordering differ in either direction? Then ask the harm question: did the group under review move toward the low-relief end?

```python
import samesame as ss

shift = ss.rank_shift(
    bowl,
    armanaleg,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"rank_shift p-value: {shift.pvalue:.2f}")

harm = ss.adverse_shift(
    -bowl,
    -armanaleg,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"adverse_shift p-value: {harm.pvalue:.2f}")
```

Expected output:

```text
rank_shift p-value: 0.25
adverse_shift p-value: 0.15
```

## 3. Read the results

The tests shuffle group labels while keeping scores fixed, and the questions stay separate:

--8<-- "snippets/two-sample-permutation-null.txt"

- **`rank_shift` (`p = 0.25`)** checks rank separation in either direction. These data give little evidence against exchangeable group labels.
- **`adverse_shift` (`p = 0.15`)** checks for movement into the low-relief tail. These data do not show clear evidence of an adverse shift.

**What we learn:** no alarm on either question. The low-relief tail did not move enough to convict Bowl — and silence is not proof that the treatments are equal. `adverse_shift` is a D-SOS noninferiority-style check, not a test of equality: it asks whether Bowl is worse off than Armanaleg. The original analysis used a fixed two-unit margin; D-SOS tests whether the candidate tail has moved toward harm. See [Equivalence and Noninferiority Testing Using SAS/STAT Software](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf) for that margin analysis.

Now leave the clinic. The same two questions follow you into production: [Monitor model scores](monitor-credit.md) asks them of a live credit model. See [API: Testing](../reference/testing.md) for the example environment and reproducibility settings.
