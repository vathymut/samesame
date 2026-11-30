# How to report a result

**Task:** record a reproducible result for review.
**You need:** a `TestResult` from a holder call.
**Prerequisites:** read [Before you test](../tutorials/before-you-test.md) first. It defines orientation and inputs.

Write down enough detail so a reviewer can rerun your test and reach the same p-value. Think of this as a handoff to a tired colleague.

## 1. Run the holder in four steps

--8<-- "snippets/holder-steps.txt"

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
```

Configuration returns a new holder. It keeps the old holder unchanged.

## 2. Report the required fields

Record these fields with each result:

1. Report `test_name` and `alternative`.
2. Report `pvalue` and `statistic`.
3. Report `seed` and `n_permutations` for each permutation test.
4. Report `ESS/n` for each weighted test.
5. Report per-model AUROC values for each paired test.

```python
print(shift.test_name, shift.alternative)
print(shift.pvalue, shift.statistic)
print(shift.extra["n_permutations"])
```

For paired tests, report the AUROC pair:

```python
y_true = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.DeLong(y_true, candidate, reference)
win = test(alternative="greater")
print(win.pvalue, win.statistic)
print(win.extra["auroc"])
```

For weighted tests, gate on ESS before you read the p-value. Reuse `source` and `target` from above:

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

See the ESS gate in [API Weighting](../reference/weighting.md).

## Expected outcome and troubleshooting

- **Complete report:** another reader can rerun the holder and reach the same p-value.
- **Missing `seed`:** the permutation p-value is not reproducible. Fix `seed` and rerun.
- **Missing `n_permutations`:** the precision is unknown. Report `extra["n_permutations"]`.
- **Collapsed ESS:** the weighted p-value loses precision. Do not read it as reassurance.

**Recap:** you ran the four holder steps and recorded the result. A complete report lets a reviewer rerun the holder and match your p-value. Good reports prevent repeat work.

## Next steps

1. Run [Quickstart](../tutorials/quickstart.md).
2. Read [Choose a test](../explanation/test-choice.md).
3. Read [Fix common mistakes](fix-common-mistakes.md) before you publish a result.

--8<-- "snippets/abbreviations.txt"
