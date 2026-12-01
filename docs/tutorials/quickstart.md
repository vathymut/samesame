# Tutorial: Quickstart

**Purpose:** run a first check on two groups of scores.
**You need:** Python 3.12 or later, `numpy`, and `samesame`.
**You learn:** set up a test, run it, and read its result.
**Prerequisites:** none.

New data can change scores without making anyone worse off. This quickstart shows two checks: whether scores tend to be higher in the group under review, and whether a measure tied to a concern has moved in the harmful direction.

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

The test keeps the scores fixed and shuffles which group each score belongs to. It compares the observed ranking with rankings from those shuffled groups. Set a seed and `n_permutations` to make the run repeatable. Configuring the test returns a new test object; the original stays unchanged.

```python
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
```

This example uses 9,999 random permutations.

## 3. Run the test and read the result

```python
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.056` and AUROC `0.94`. The target scores tend to rank higher than the source scores in this example. The test gives a weak signal of a difference; it does not show that outcomes got worse.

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

This check focuses on the high-risk end of the scores, not the average. A small p-value is a reason to investigate, not proof that outcomes got worse.

## Before you use this with real data

- If a model produced the values, do not use predictions from observations it trained on. See [Monitor model scores](monitor-credit.md) for an example.
- Check the score direction and inputs before relying on a result. See [Fix common mistakes](../how-to/fix-common-mistakes.md).
- Record the seed and `n_permutations` so a reviewer can reproduce the test. See [Report a result](../how-to/report-a-result.md).

**Recap:** you compared two groups, then checked for movement in a direction linked to harm. These are different questions. Choose values that match the outcome you care about.

## Next steps

1. See [Choose a test](../explanation/test-choice.md) to match a test to your question.
2. Try [Test synthetic shift](synthetic-shift.md) for a no-download example, or [Compare outcomes](check-drug-efficacy.md) for a real-outcome example.
3. Follow [Monitor model scores](monitor-credit.md) for a production example.
4. Use [Report a result](../how-to/report-a-result.md) to make your findings reproducible.

--8<-- "snippets/abbreviations.txt"
