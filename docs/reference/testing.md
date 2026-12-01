# API: Testing

Each test object holds the data and settings for one comparison. Call it to run the test. This page summarizes the available tests and their exact inputs and results.

## Pick a test

See [Choose a test](../explanation/test-choice.md) to match a task to a test. Exact inputs and results are listed on the pages for [`MannWhitneyU`](mann-whitney-u.md), [`Dsos`](dsos.md), [`DeLong`](delong.md), and [`Venkatraman`](venkatraman.md).

## Run a test

--8<-- "snippets/holder-steps.txt"

The holder keeps your data and settings together. Configuration returns a new holder and leaves the original unchanged.

## Design note

The holder pattern takes inspiration from [R `infer`](https://infer.netlify.app/) for separating test steps and [Julia `HypothesisTests.jl`](https://juliastats.org/HypothesisTests.jl/stable/) for holder objects and frozen results.

For two-group tests, `source` is the reference group and `target` is the group under review. For paired model tests, `candidate` is the model being considered and `reference` is the baseline.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
```

`DeLong` uses an asymptotic normal test by default and needs no permutation settings. To use its permutation version, call `.set_permutation(...)` before running the test.

## Set batch for large runs

Permutation settings default to `seed=None`, `n_permutations=9999`, and `batch=None`. Set a seed to repeat sampled results.

--8<-- "snippets/permutation-batch.txt"

Batching limits peak memory by processing permutations in chunks. With `batch=100`, the test processes 100 permutations at a time. Keep the seed, permutation count, and batch size fixed when reproducing a sampled result.

## Results

Each call returns a frozen [`TestResult`](#samesame.TestResult). Its fields cannot be reassigned. Some values inside `extra` can be mutable; permutation `null` arrays are read-only. The result holds the p-value (`pvalue`), the observed measure (`statistic`), the test name, the direction tested, and additional details in `extra`.

A p-value measures how unusual the observed result would be if the test's null hypothesis were true. The selected `alternative` defines which results count as more extreme. A p-value is not the probability that the null is true or a measure of harm. The meaning of `statistic` depends on the test:

| Test | `statistic` | `test_name` | `alternative` |
|---|---|---|---|
| `MannWhitneyU` | AUROC with `source = 0` and `target = 1` | `Mann-Whitney U (permutation)` | `two-sided` |
| `Dsos` | Tail-weighted AUC; it is not AUROC | `D-SOS (permutation)` | `greater` |
| `DeLong` | `AUROC(candidate) - AUROC(reference)` | `DeLong (asymptotic)` or `DeLong (permutation)` | caller selects |
| `Venkatraman` | Non-negative summed gap between paired ROC curves | `Venkatraman (permutation)` | `two-sided` |

AUROC is the area under the receiver operating characteristic curve. It summarizes how well a score ranks cases with and without the outcome.

Permutation tests compare the observed result with a permutation distribution. The two-sample tests permute group labels while keeping scores and weights fixed; paired tests swap candidate and reference predictions within each case. The observed configuration contributes to the tail count, so permutation p-values are not zero. A two-sided test checks for a difference in either direction.

`n_permutations` is the requested number of resamples. If SciPy can enumerate all possible arrangements with fewer resamples, it evaluates them all. In that case, `extra["null"]` has fewer entries than the requested count, while `extra["n_permutations"]` still reports the requested count.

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
