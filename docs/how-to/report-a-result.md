# How to report a result

**Task:** record enough detail for someone else to repeat your analysis.
**You need:** a `TestResult` from a completed test.

Treat the report as a handoff to someone who has not seen your analysis. Include the question, data setup, test choices, and settings—not only the p-value.

## 1. Run the test

--8<-- "snippets/holder-steps.txt"

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
shift = test()
```

Configuration returns a new test object and leaves the original unchanged. Set both the random seed and `n_permutations` so another reader can reproduce the permutation test.

## 2. Record the details a reviewer needs

For every result, record:

1. The practical question, how you defined the score, and the null hypothesis and alternative.
2. The group definitions (`source` and `target`) or the paired cases and known outcomes.
3. The test name and the direction you asked it to check (`test_name`, `alternative`).
4. The p-value and observed statistic or contrast (`pvalue`, `statistic`).
5. The random seed (if sampling permutations) and requested `n_permutations`.
6. The effective sample size relative to the original sample size (`ESS/n`) for each weighted test.
7. Each model's AUROC for a paired model comparison.

```python
print(shift.test_name, shift.alternative)
print(shift.pvalue, shift.statistic)
print(shift.extra["n_permutations"])
```

For a paired model comparison, include each model's AUROC. This shows the size and direction of the difference:

```python
y_true = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.DeLong(y_true, candidate, reference)
win = test(alternative="greater")
print(win.pvalue, win.statistic)
print(win.extra["auroc"])
```

For a weighted test, check ESS before interpreting the p-value. Reuse `source` and `target` from above:

```python
two = ss.MannWhitneyU(source, target)
weighted = two.overlap(
    np.array([0.2, 0.3, 0.4, 0.5]),
    np.array([0.5, 0.6, 0.7, 0.8]),
    shrinkage=0.5,
)
weighted = weighted.set_permutation(seed=np.random.default_rng(12345))
print(weighted.ess)
result = weighted()
print(result.pvalue, result.statistic)
```

See [API: Weighting](../reference/weighting.md) for the ESS check.

## Check the report before sharing it

- **Missing seed:** another run may produce a different permutation result. Set a seed and rerun.
- **Missing permutation count:** the run's resolution is unclear. Record `extra["n_permutations"]`.
- **Low ESS:** weighting left little information. Report ESS beside the p-value and do not treat a larger p-value as reassurance.
- **Missing model AUROCs:** the reader cannot tell which model scored higher.

**Recap:** record what you tested, what result you got, and the settings needed to repeat the run.

## Next steps

1. See [Quickstart](../tutorials/quickstart.md) for the basic test setup.
2. Check [Fix common mistakes](fix-common-mistakes.md) before sharing the result.

--8<-- "snippets/abbreviations.txt"
