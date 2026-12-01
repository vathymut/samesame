# API: Testing

Each test is a callable holder: it holds data, and a call runs the test. Start here when you know the question but not the call. The four steps never change.

## Choose a test

--8<-- "snippets/test-choice-table.txt"

Open each page for signatures: [`MannWhitneyU`](mann-whitney-u.md), [`Dsos`](dsos.md), [`DeLong`](delong.md), [`Venkatraman`](venkatraman.md).

Read [Choose a test](../explanation/test-choice.md) to match the test to the question and [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to separate rank win from shape change.

## Run a test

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

Asymptotic `DeLong` needs no configuration. Permutation `DeLong` uses `.set_permutation(...)`.

## Set batch for large runs

Defaults are `seed=None`, `n_permutations=9999`, and `batch=None`. Fix `seed` for reruns.

--8<-- "snippets/permutation-batch.txt"

Batch keeps the p-value identical and caps peak memory. Without `batch` the vectorized null holds `B * n` values at once; with `batch=100` it processes 100 resamples at a time.

| Case | n | B | `batch` | sec |
|---|---|---:|:---:|---:|
| `MannWhitneyU` | 1000 | 999 | `None` | 0.02 |
| `MannWhitneyU` | 1000 | 999 | `100` | 0.02 |
| `Dsos` | 1000 | 999 | `None` | 0.03 |
| `Dsos` | 1000 | 999 | `100` | 0.02 |
| `DeLong` asymptotic | 600 | 0 | - | 0.00 |
| `DeLong` permutation | 600 | 999 | `None` | 0.06 |
| `DeLong` permutation | 600 | 999 | `100` | 0.07 |

Timings come from one laptop run. Rerun them with `uv run python docs/code/bench/permutation_bench.py`. Prefer asymptotic `DeLong` for routine ranking; use permutation for small samples or edge AUROC values.

## Results

Each call returns a frozen [`TestResult`](#samesame.TestResult). The result holds `pvalue`, `statistic`, `test_name`, `alternative`, and `extra`. The `statistic` depends on the test:

| Test | `statistic` | `test_name` | `alternative` |
|---|---|---|---|
| `MannWhitneyU` | AUROC with `source = 0` and `target = 1` | `Mann-Whitney U (permutation)` | `two-sided` |
| `Dsos` | Tail-weighted AUC; it is not AUROC | `D-SOS (permutation)` | `greater` |
| `DeLong` | `AUROC(candidate) - AUROC(reference)` | `DeLong (asymptotic)` or `DeLong (permutation)` | caller selects |
| `Venkatraman` | Non-negative summed gap between paired ROC curves | `Venkatraman (permutation)` | `two-sided` |

Permutation calls use `scipy.stats.permutation_test` with the plus-one rule `(count + 1) / (n_permutations + 1)`. Permutation p-values never equal zero exactly. A two-sided test doubles the smaller one-sided tail.

## Contracts and pitfalls

- **`Dsos` orientation:** higher scores must mean more harm. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md).
- **Out-of-sample model scores:** see [Monitor model scores](../tutorials/monitor-credit.md) and [Compare models](../tutorials/compare-scorers.md).
- **Out-of-fold domain probabilities:** see [Common-support weighting](../explanation/common-support-weighting.md).
- **Reproducibility:** see [Report a result](../how-to/report-a-result.md) for the report fields.
- **Weighting:** start unweighted. See [API Weighting](weighting.md) for the overlap question.

See [Fix common mistakes](../how-to/fix-common-mistakes.md) for each check.

## Design note

Holders keep steps separate. Make holder, configure holder, call holder, read `pvalue`. Configuration returns a new holder. It keeps the old holder unchanged. The design follows [infer](https://infer.netlify.app/) for steps and [HypothesisTests.jl](https://juliastats.org/HypothesisTests.jl/stable/) for holders and frozen `TestResult`.

## Next steps

- Run [Monitor model scores](../tutorials/monitor-credit.md).
- Run [Compare models](../tutorials/compare-scorers.md).
- Read [API Weighting](weighting.md).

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
