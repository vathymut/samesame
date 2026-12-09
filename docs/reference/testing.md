# API: Testing

Use this page to run a test with a holder and read its result. Start with [Choose a test](../explanation/test-choice.md) if you need help matching a method to your decision. Exact inputs and results are on the pages for [`MannWhitneyU`](mann-whitney-u.md), [`Dsos`](dsos.md), [`DeLong`](delong.md), and [`Venkatraman`](venkatraman.md).

## Run a test

--8<-- "snippets/holder-steps.txt"

The holder keeps the input data. Read the observed measure without resampling from the holder's `statistic` property. Pass options to `.permutation()` or `.asymptotic()`; the holder does not store them.

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

test = ss.MannWhitneyU(candidate, reference)
shift = test.permutation(
    seed=np.random.default_rng(12345)
)
```

`DeLong` uses `.asymptotic(alternative=...)` or `.permutation(alternative=..., ...)`. `Dsos` uses `.permutation(...)` only.

## Design note

The holder pattern takes inspiration from [R `infer`](https://infer.netlify.app/) for separating test steps and [Julia `HypothesisTests.jl`](https://juliastats.org/HypothesisTests.jl/stable/) for holder objects and frozen results.

For two-group tests, `candidate` is the group under review and `reference` is the baseline. For paired model tests, `candidate` is the model under review and `reference` is the baseline. See [Terminology](terminology.md) for the shared terms.

## Set batch for large runs

`.permutation()` accepts `seed=0`, `n_permutations=9999`, and `batch=None`. `DeLong` also accepts `alternative`, which defaults to `"two-sided"`; `"greater"` and `"less"` select a one-sided direction. The other tests have a fixed direction. The default seed repeats the same sampled run. Pass `seed=None` for a non-repeatable run. `seed` accepts `None`, an integer, `numpy.random.Generator`, or `numpy.random.SeedSequence`. Two-sample holders accept `weights` in the constructor; build them with `Weights.from_probabilities` and check `weights.ess`; see [API: Weighting](weighting.md).

--8<-- "snippets/permutation-batch.txt"

## Reproducibility

--8<-- "snippets/reproducibility.txt"

## Results

Each `.permutation()` or `.asymptotic()` call returns a frozen [`TestResult`](#samesame.TestResult). Its fields cannot be reassigned. The result holds the p-value (`pvalue`), the observed measure (`statistic`), the test name (`test_name`), and the test's direction (`alternative`). Equality compares these four fields. `pvalue` must be in `[0, 1]`. Asymptotic `DeLong` computes its p-value from a normal approximation internally; it does not report the standard error or z-score. Compute other summaries, such as AUROC values, from your own data.

A p-value measures how unusual the observed result would be if the test's null hypothesis were true. The selected `alternative` defines which results count as more extreme. A p-value is not the probability that the null is true or a measure of harm. The meaning of `statistic` depends on the test:

| Test | `statistic` | `test_name` | `alternative` |
|---|---|---|---|
| `MannWhitneyU` | AUROC with `candidate = 1` and `reference = 0` | `Mann-Whitney U (permutation)` | `two-sided` |
| `Dsos` | Tail-weighted AUC (related to WAUC); it is not AUROC | `D-SOS (permutation)` | `greater` |
| `DeLong` | `AUROC(candidate) - AUROC(reference)` | `DeLong (asymptotic)` or `DeLong (permutation)` | caller selects |
| `Venkatraman` | Non-negative summed difference in total errors across rank thresholds | `Venkatraman (permutation)` | `greater` |

AUROC is the area under the receiver operating characteristic curve. See [Terminology](terminology.md) for the core terms and the names these tests use in other software. `alternative` always matches the value passed to SciPy. `Venkatraman` uses `greater` because the gap cannot be negative.

Permutation tests compare the observed result with a permutation distribution. The observed configuration contributes to the tail count, so permutation p-values are not zero.

--8<-- "snippets/two-sample-permutation-null.txt"

Paired permutation tests swap candidate and reference predictions within each case and assume that these scores are exchangeable within each case. The asymptotic `DeLong` test instead tests a zero AUROC difference against a normal reference distribution. Each test page describes its statistic and alternative.

## Repeated monitoring

Each p-value describes one comparison. It does not control false alerts across many metrics, groups, or time windows. For ongoing monitoring, define the comparisons and alert policy in advance, and use a method that accounts for repeated testing.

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

## Next steps

- Use [Choose a test](../explanation/test-choice.md) to select a comparison.
- See the individual test references for inputs and test-specific results: [`MannWhitneyU`](mann-whitney-u.md), [`Dsos`](dsos.md), [`DeLong`](delong.md), and [`Venkatraman`](venkatraman.md).
