# API: Testing

Use this page to run a test with a holder and read its result. Start with [Choose a test](../explanation/test-choice.md) if you need help matching a method to your decision. Exact inputs and results are on the pages for [`MannWhitneyU`](mann-whitney-u.md), [`Dsos`](dsos.md), [`DeLong`](delong.md), and [`Venkatraman`](venkatraman.md).

## Terms

The examples use the same terms throughout.

| Term | Meaning |
|---|---|
| `candidate` | The sample or model under review. |
| `reference` | The baseline sample, model, or distribution. |
| Score | A numeric value for one observation. A score is not an outcome. |
| Adverse shift | A move toward worse outcomes in the `candidate` sample. |
| `labels` | Known outcome for each case in a paired test: `0` or `1`. |
| `overlap_weights` | Mean-normalized overlap weights for common support. Pass them to the constructor. |

Other packages use different names for the two samples. In domain-shift work, `target` or `test` means `candidate`, and `source`, `control`, or `training` means `reference`. In supervised learning, `target` can also mean the outcome; this package calls that `labels`.

All two-sample constructors take `candidate` first and `reference` second. The paired tests take `labels` first, then `candidate` and `reference` for the same cases.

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

Two-sample holders accept `overlap_weights` in the constructor. Build them with `Overlap.from_probs` and check `weights.ess`; see [API: Weighting](weighting.md).

## Read the result

Each `.permutation()` or `.asymptotic()` call returns a frozen [`TestResult`](#samesame.TestResult). Its fields cannot be reassigned.

| Field | Meaning |
|---|---|
| `pvalue` | Probability of a statistic at least as extreme as the observed one, under the test's null. |
| `statistic` | Observed measure. [Results by test](#results-by-test) gives the measure for each test. |
| `test_name` | Test and inference method, as plain text. |
| `alternative` | Direction used to assess the statistic. |

Equality compares these four fields. `pvalue` must lie in `[0, 1]`. Asymptotic `DeLong` computes its p-value from a normal approximation internally; it does not report the standard error or z-score. Compute other summaries, such as AUROC values, from your own data.

!!! note "What a p-value is not"

    A p-value measures how unusual the observed result would be if the test's null hypothesis were true. The selected `alternative` defines which results count as more extreme. A p-value is not the probability that the null is true, and it is not a measure of harm.

## Results by test

The meaning of `statistic` depends on the test:

| Test | `statistic` | `test_name` | `alternative` |
|---|---|---|---|
| `MannWhitneyU` | AUROC with `candidate = 1` and `reference = 0` | `Mann-Whitney U (permutation)` | `two-sided` |
| `Dsos` | Tail-weighted AUC (related to WAUC); it is not AUROC | `D-SOS (permutation)` | `greater` |
| `DeLong` | `AUROC(candidate) - AUROC(reference)` | `DeLong (asymptotic)` or `DeLong (permutation)` | caller selects |
| `Venkatraman` | Non-negative summed difference in total errors across rank thresholds | `Venkatraman (permutation)` | `greater` |

AUROC is the area under the receiver operating characteristic curve. `samesame` reports AUROC for `MannWhitneyU`, not `U`, and a difference in AUROC for `DeLong`, not `Z` or χ². Compare the statistic, not the field name. Each test page lists the calls and statistic names used by other software. `alternative` always matches the value passed to SciPy. `Venkatraman` uses `greater` because the gap cannot be negative.

## Permutation p-values

Permutation tests compare the observed result with a permutation distribution. The observed configuration contributes to the tail count, so permutation p-values are not zero.

--8<-- "snippets/two-sample-permutation-null.txt"

Paired permutation tests swap candidate and reference predictions within each case and assume that these scores are exchangeable within each case. The asymptotic `DeLong` test instead tests a zero AUROC difference against a normal reference distribution. Each test page describes its statistic and alternative.

## Options for large runs

`.permutation()` accepts `seed`, `n_permutations`, and `batch`.

- `seed` defaults to `0`, so the same call repeats the same sampled run. Pass `seed=None` for a non-repeatable run. `seed` accepts `None`, an integer, `numpy.random.Generator`, or `numpy.random.SeedSequence`.
- `n_permutations` defaults to `9999`. If it is large enough, SciPy evaluates the full index-permutation distribution: `n!` for the two-sample label permutation and `2**n` for the paired swap, where `n` is the pooled sample size or the number of cases. That is not the same as every distinct group assignment.
- `batch` limits peak memory. The snippet below shows a starting value.
- `DeLong` also accepts `alternative`, which defaults to `"two-sided"`. `"greater"` and `"less"` select a one-sided direction. The other tests have a fixed direction.

--8<-- "snippets/permutation-batch.txt"

## Reproducibility

--8<-- "snippets/reproducibility.txt"

### Dataset tutorials

[Monitor model scores](../tutorials/monitor-credit.md), [Weight for common support](../tutorials/weight-for-common-support.md), and [Test with overlap weights](../tutorials/test-with-overlap-weights.md) download the HELOC data from OpenML; [Compare models](../tutorials/compare-scorers.md) downloads the same data. They are slower than the examples above, and the offline test run does not cover them. Each script declares its dependencies in a PEP 723 header. Run a script with `uv`:

```bash
uv run docs/code/credit/common_support_heloc.py
uv run docs/code/credit/compare_scorers_heloc.py
```

The header declares Python 3.12 or later, NumPy, SciPy, scikit-learn 1.4 or later, `liac-arff`, and `samesame` 0.6.0 or later. `uv` builds a separate environment from these declarations, so the scripts do not use `uv.lock`. The note above lists the exact versions that produced the printed output.

## Repeated monitoring

Each p-value describes one comparison. It does not control false alerts across many metrics, groups, or time windows. For ongoing monitoring, define the comparisons and alert policy in advance, and use a method that accounts for repeated testing.

## Design note

The holder pattern takes inspiration from [R `infer`](https://infer.netlify.app/) for separating test steps and [Julia `HypothesisTests.jl`](https://juliastats.org/HypothesisTests.jl/stable/) for holder objects and frozen results.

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
