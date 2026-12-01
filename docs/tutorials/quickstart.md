# Tutorial: Quickstart

**Purpose:** run a first check on two groups of scores.
**You need:** Python 3.12 or later, `numpy`, and `samesame`.
**You learn:** set up a test, run it, and read its result.
**Prerequisites:** none.

An alert can show that a system changed. It cannot tell you whether anyone is worse off. This quickstart asks two separate questions: do the values differ between groups, and are they moving in a direction linked to harm?

Install `samesame`:

```bash
python -m pip install samesame
```

## 1. Set up the groups

Each number is one application's predicted risk. `source` is the reference group; `target` is the group under review. In this example, higher risk means more concern.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
```

## 2. Set the test options

This test uses random rearrangements to judge how unusual the observed difference is. Set a seed and a number of rearrangements so another run can reproduce it. Configuration returns a new test object; it does not change the original.

```python
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
```

This example uses 9,999 rearrangements. See [Report a result](../how-to/report-a-result.md) for what to record.

## 3. Run the test and read the result

```python
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.056` and AUROC `0.94`. The groups tend to have different values, but this is weak evidence of a difference. It does not show that outcomes got worse.

## 4. Check a direction linked to harm

Use `Dsos` when you have chosen a value that is tied to an outcome you care about. It expects higher values to mean more harm. If lower values mean worse outcomes, reverse their sign before testing.

```python
test = ss.Dsos(source, target)
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
harm = test()
print(harm.pvalue)
```

## Before you use this with real data

- If a model produced the values, do not use predictions from observations it trained on. See [Monitor model scores](monitor-credit.md) for an example.
- Record the seed and number of rearrangements so a reviewer can repeat the test. See [Report a result](../how-to/report-a-result.md).

**Recap:** you compared two groups, then checked for movement in a direction linked to harm. These are different questions. Choose values that match the outcome you care about.

## Next steps

1. See [Choose a test](../explanation/test-choice.md) to match a test to your question.
2. Follow [Monitor model scores](monitor-credit.md) for a production example.
3. Use [Report a result](../how-to/report-a-result.md) to make your findings reproducible.

--8<-- "snippets/abbreviations.txt"
