# Same data, different null

A score can move in the safe direction. A test of difference rejects; a test of adverse shift does not. The null decides the question.

## The data

The `candidate` scores are lower than the `reference` scores. Higher scores mean more harm, so this shift is in the safe direction.

```python
import numpy as np

candidate = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
reference = np.array([0.50, 0.60, 0.70, 0.80, 0.90])
```

## Two nulls, two answers

Run both tests on the same arrays:

```python
import samesame as ss

difference = ss.MannWhitneyU(candidate, reference).permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(
    f"MannWhitneyU: p={difference.pvalue:.4f}, "
    f"AUROC={difference.statistic:.4f}"
)

harm = ss.Dsos(candidate, reference).permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"Dsos: p={harm.pvalue:.4f}, statistic={harm.statistic:.4f}")
```

Expected output:

```text
MannWhitneyU: p=0.0166, AUROC=0.0200
Dsos: p=1.0000, statistic=0.0000
```

| Test | Null | p-value | Reading |
|---|---|---|---|
| `MannWhitneyU` | Group labels are exchangeable. | 0.0166 | The groups differ. |
| `Dsos` | The candidate sample is not substantively worse. | 1.0000 | No evidence of harm. |

## Why the p-values differ

`MannWhitneyU` is two-sided. It counts a shift in either direction as evidence against exchangeability. `Dsos` is one-sided. It asks whether the candidate sample moved into the high end of a score that you linked to harm. A lower candidate sample is evidence against adverse shift, so the one-sided p-value is 1.

The same logic applies to other packages. SciPy's `mannwhitneyu` uses the same rank statistic and a null of equal distributions; its p-value is close to `MannWhitneyU` here. The difference is in the question, not the arithmetic.

## What this does not mean

- `MannWhitneyU` rejecting does not show harm.
- `Dsos` not rejecting does not show that the samples are equal.
- Neither test shows that the score is well calibrated or that outcomes are unchanged.

## Next steps

- Use [Choose a test](test-choice.md) to match a null to your decision.
- See [Benign vs harmful shift](benign-vs-harmful-shift.md) to choose a score and direction.
