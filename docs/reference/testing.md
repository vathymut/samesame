# API: Testing

Each test object holds the data and settings for one comparison. Call it to run the test. This page summarizes the available tests and their exact inputs and results.

## Pick a test

--8<-- "snippets/test-choice-table.txt"

Open a test page for its signature and details: [`MannWhitneyU`](mann-whitney-u.md), [`Dsos`](dsos.md), [`DeLong`](delong.md), or [`Venkatraman`](venkatraman.md).

See [Choose a test](../explanation/test-choice.md) for help matching a test to a practical question. Read [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to understand the two ways to compare models.

## Run a test

--8<-- "snippets/holder-steps.txt"

The holder keeps your data and settings together. Configuration returns a new holder and leaves the original unchanged.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
```

`DeLong` uses an approximation by default and needs no permutation settings. To use its permutation version, call `.set_permutation(...)` before running the test.

## Set batch for large runs

The defaults are `seed=None`, `n_permutations=9999`, and `batch=None`. Set a seed when you need repeatable permutation results.

--8<-- "snippets/permutation-batch.txt"

Batching keeps the p-value the same while reducing peak memory use. Without `batch`, the vectorized calculation can hold `B * n` values at once. With `batch=100`, it processes 100 rearrangements at a time.

| Case | n | B | `batch` | sec |
|---|---|---:|:---:|---:|
| `MannWhitneyU` | 1000 | 999 | `None` | 0.02 |
| `MannWhitneyU` | 1000 | 999 | `100` | 0.02 |
| `Dsos` | 1000 | 999 | `None` | 0.03 |
| `Dsos` | 1000 | 999 | `100` | 0.02 |
| `DeLong` asymptotic | 600 | 0 | - | 0.00 |
| `DeLong` permutation | 600 | 999 | `None` | 0.06 |
| `DeLong` permutation | 600 | 999 | `100` | 0.07 |

These timings come from one laptop and will vary. Rerun them with `uv run python docs/code/bench/permutation_bench.py`. For routine ranking comparisons, use the default `DeLong` approximation. Consider the permutation version for small samples, AUROC values near 0 or 1, or when you need the same kind of comparison as the other permutation tests.

## Results

Each call returns a frozen [`TestResult`](#samesame.TestResult). It holds the p-value (`pvalue`), the observed measure (`statistic`), the test name, the direction tested, and additional details in `extra`. The meaning of `statistic` depends on the test:

| Test | `statistic` | `test_name` | `alternative` |
|---|---|---|---|
| `MannWhitneyU` | AUROC with `source = 0` and `target = 1` | `Mann-Whitney U (permutation)` | `two-sided` |
| `Dsos` | Tail-weighted AUC; it is not AUROC | `D-SOS (permutation)` | `greater` |
| `DeLong` | `AUROC(candidate) - AUROC(reference)` | `DeLong (asymptotic)` or `DeLong (permutation)` | caller selects |
| `Venkatraman` | Non-negative summed gap between paired ROC curves | `Venkatraman (permutation)` | `two-sided` |

Permutation tests compare the observed result with results from rearranged labels or paired model predictions. The p-value uses the plus-one rule `(count + 1) / (n_permutations + 1)`, so it is never exactly zero. A two-sided test checks for a difference in either direction.

## Contracts and pitfalls

- **`Dsos` direction:** higher scores must mean more harm. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
- **Out-of-sample model scores:** see [Monitor model scores](../tutorials/monitor-credit.md) and [Compare models](../tutorials/compare-scorers.md).
- **Out-of-fold domain probabilities:** see [Common-support weighting](../explanation/common-support-weighting.md).
- **Reproducibility:** see [Report a result](../how-to/report-a-result.md) for the report fields.
- **Weighting:** start unweighted. See [API: Weighting](weighting.md) for the overlap question.

See [Fix common mistakes](../how-to/fix-common-mistakes.md) for each check.

## Design note

The holder keeps the steps separate: create it with data, configure it, call it, and read `pvalue`. Configuration returns a new holder and leaves the old one unchanged. The design follows [infer](https://infer.netlify.app/) for the steps and [HypothesisTests.jl](https://juliastats.org/HypothesisTests.jl/stable/) for holders and frozen results.

## Next steps

- Follow [Monitor model scores](../tutorials/monitor-credit.md) for a sample comparison.
- Follow [Compare models](../tutorials/compare-scorers.md) for a paired comparison.
- See [API: Weighting](weighting.md) for overlap weights.

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Mann and Whitney, “On a Test of Whether One of Two Random Variables Is Stochastically Larger than the Other,” *Annals of Mathematical Statistics*, 1947. The package does not implement asymptotic `MannWhitneyU`. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` instead.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.

## Objects

::: samesame.TestResult
    options:
      show_root_heading: true
      heading_level: 3

--8<-- "snippets/abbreviations.txt"
