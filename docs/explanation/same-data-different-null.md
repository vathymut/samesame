# Same data, different null

Same scores. Two tests. Two verdicts. One test rejects. The other shrugs. Neither test made an arithmetic error — the null picked the winner before the data spoke.

A score can move in the safe direction. A test of difference rejects; a test of adverse shift does not. The null decides the question.

## The data

The plot in one line: no `candidate` score exceeds a `reference` score, and one pair ties at 0.50. Higher scores mean more harm, so this shift walks away from danger. Watch what each test does with good news.

```python
import numpy as np

candidate = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
reference = np.array([0.50, 0.60, 0.70, 0.80, 0.90])
```

## Two nulls, two answers

Run both tests on the same arrays:

```python
import samesame as ss

difference = ss.rank_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(
    f"rank_shift: p={difference.pvalue:.4f}, "
    f"AUROC={difference.statistic:.4f}"
)

harm = ss.adverse_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"adverse_shift: p={harm.pvalue:.4f}, statistic={harm.statistic:.4f}")
```

Expected output:

```text
rank_shift: p=0.0166, AUROC=0.0200
adverse_shift: p=1.0000, statistic=0.0000
```

| Test | Null | p-value | Reading |
|---|---|---|---|
| `rank_shift` | Group labels are exchangeable. | 0.0166 | The groups differ. |
| `adverse_shift` | The candidate sample is not substantively worse. | 1.0000 | No evidence of harm. |

## Why the p-values differ

Two judges, two laws. `rank_shift` is two-sided. It counts a shift in either direction as evidence against exchangeability. `adverse_shift` (the D-SOS test) is one-sided. It asks whether the candidate sample moved into the high end of a score that you linked to harm. A lower candidate sample is evidence against adverse shift, so the one-sided p-value is 1.

The same logic applies to other packages. SciPy's `mannwhitneyu` uses the same rank statistic and a null of equal distributions; its p-value is close to `rank_shift` here. The difference is in the question, not the arithmetic. Same arithmetic, different law, opposite verdict.

## Reading the results

Close the case correctly:

- `rank_shift` rejected because the groups differ in ranking; the difference may still be harmless.
- `adverse_shift` did not reject because this candidate sample has not shown a harmful tail shift.
- Both tests describe score behavior; calibration and outcomes are separate checks.

## Next steps

- Use [Choose a test](test-choice.md) to match a null to your decision.
- See [Benign vs harmful shift](benign-vs-harmful-shift.md) to choose a score and direction.
