# Tutorial: Test synthetic shift

**Purpose:** try the tests without downloading a dataset.
**You need:** Python 3.12 or later, `numpy`, and `samesame`.
**You learn:** create two groups of sample values and check them in two ways.
**Prerequisites:** none. [Quickstart](quickstart.md) explains the basic test setup.

This example uses generated data, so it needs no download and runs quickly. The target distribution has a higher population mean. You will test rank separation, then whether scores moved into the tail linked to harm.

## 1. Create sample data

Here, higher values represent more harm.

```python
import numpy as np

rng = np.random.default_rng(12345)
source = rng.normal(0.0, 1.0, 500)
target = rng.normal(0.5, 1.0, 500)
```

`source` contains 500 reference values. `target` contains 500 values under review. Their population means differ by 0.5.

## 2. Check whether the groups differ

First compare the overall ordering of values in the two groups:

```python
import samesame as ss

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.0002` and AUROC `0.65`. The AUROC estimates the probability that a randomly chosen target value ranks above a source value (ties count as half). The permutation result is evidence against the null of equal score distributions (exchangeable group labels), but does not by itself establish harm.

## 3. Check movement toward harm

The values already increase with harm, so pass them as-is:

```python
test = ss.Dsos(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
harm = test()
print(harm.pvalue, harm.statistic)
```

Expected output: p-value `0.0001`. The new group has more values in the high end of the range. `Dsos` focuses on that part of the values.

## 4. What the results tell you

- **Group comparison:** `MannWhitneyU` tests whether the rank probability differs from `0.5`.
- **Harm check:** `Dsos` checks for movement into the high-value range you defined as harmful.
- **No outcome labels needed:** both checks use the values alone. You can run them before outcomes are available.

**Recap:** the same data can answer different questions. First check whether the groups differ; then check whether the change points toward a concern you defined.

## Next steps

1. See [Choose a test](../explanation/test-choice.md) to pick a check for your question.
2. Follow [Compare outcomes](check-drug-efficacy.md) for a real outcome example.
3. Use [Report a result](../how-to/report-a-result.md) to record a repeatable run.

--8<-- "snippets/abbreviations.txt"
