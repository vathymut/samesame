# API: Testing

Tutorials end with a decision. This page is the field manual for that moment. It defines the shared terms, shows one call, and reads the result fields.

Start with [Choose a test](../explanation/test-choice.md) if you need help matching a method to your decision. Exact inputs and results are on the pages for [`rank_shift`](rank-shift.md), [`adverse_shift`](dsos.md), [`auroc_difference`](delong.md), [`roc_curve_difference`](venkatraman.md), and [`CIF`](cif-band.md).

## Terms

One cast, used on every page. Learn these names once, and every tutorial reads the same way:

| Term | Meaning |
|---|---|
| `candidate` | The sample or model under review. |
| `reference` | The baseline sample, model, or distribution. |
| Score | A numeric value for one observation. A score is not an outcome. |
| Adverse shift | A move toward worse outcomes in the `candidate` sample. |
| `labels` | Known outcome for each case in a paired test: `0` or `1`. |
| `overlap_weights` | Mean-normalized overlap weights for common support. Pass them to the function. |
| `events` | Integer cause codes for competing-risks data: `0` is censored; positive integers name causes. |
| CIF | Cumulative incidence function: the probability of a cause-specific event by time `t` in the presence of competing risks. |
| Predicted CIF | A marginal predicted cumulative incidence curve of shape `(grid.size,)`, for example averaged over case-level predictions, passed to `gof_test`. |
| `CIF.band` | Simultaneous wild-bootstrap confidence band for one cause-specific Aalen-Johansen CIF. Its `gof_test` method compares a marginal predicted CIF with the observed curve. |
| Aalen-Johansen | Non-parametric competing-risks CIF estimator. It differs from one minus the Kaplan-Meier estimator when competing events exist. |
| Wild bootstrap | Multiplier resampling with fixed data and zero-mean, variance-one weights. `CIF.band` uses `Poisson(1) - 1` weights. |

Other packages use different names for the two samples. In domain-shift work, `target` or `test` means `candidate`, and `source`, `control`, or `training` means `reference`. In supervised learning, `target` can also mean the outcome; this package calls that `labels`.

All test functions accept their data arrays positionally or by keyword: two-sample functions use `(candidate, reference)` order, and paired functions use `(labels, candidate, reference)` order. Tuning options and `CIF.band` arguments are keyword-only. Examples use keywords for paired inputs because three same-shape arrays are easy to swap.

## Run a test

--8<-- "snippets/function-steps.txt"

Use the one-call functions for two-sample and paired tests, and the `CIF` workflow for competing risks. Asymptotic `auroc_difference` ignores the sampling options; see [Test options](#test-options) for the choices for each test.

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

shift = ss.rank_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
)
```

`auroc_difference(..., method="asymptotic")` is the default; pass `method="permutation"` to swap candidate and reference scores within each case. `rank_shift` and `auroc_difference` also accept `alternative` (`"two-sided"` default, `"greater"`, or `"less"`). `adverse_shift` and `roc_curve_difference` are one-sided by design and take no `alternative`; they always report `"greater"`.

Each function validates its inputs. Permutation and asymptotic tests return one frozen `TestResult`; there are no holder objects to manage. `CIF.band` returns a frozen `CIFBand`; call `band.gof_test(predicted)` to get a `TestResult` from the same bootstrap run. Call `band.to_polars()` for a long tidy Polars DataFrame when the optional `samesame[frames]` extra is installed.

Two-sample functions accept `overlap_weights=`. Build them with `OverlapWeights.from_probs` and check `weights.ess`; see [API: Weighting](weighting.md).

## Read the result

The call returns. Now read the verdict. Each call returns a frozen [`TestResult`](#samesame.TestResult). Its fields cannot be reassigned.

| Field | Meaning |
|---|---|
| `pvalue` | Probability of a statistic at least as extreme as the observed one, under the test's null. |
| `statistic` | Observed measure. [Results by test](#results-by-test) gives the measure for each test. |
| `test_id` | Test that produced the result: `rank_shift`, `adverse_shift`, `auroc_difference`, `roc_curve_difference`, or `cif_gof`. |
| `method` | Inference method: `permutation`, `asymptotic`, or `wild_bootstrap`. |
| `alternative` | Direction used to assess the statistic. |

Equality compares these five fields. `pvalue` must lie in `[0, 1]`, and `statistic` must be finite. Asymptotic `auroc_difference` computes its p-value from a normal approximation internally; it does not report the standard error or z-score. Compute other summaries, such as AUROC values, from your own data.

## Results by test

The meaning of `statistic` depends on the test:

| Test | `statistic` | `test_id` | `method` | `alternative` |
|---|---|---|---|---|
| `rank_shift` | AUROC with `candidate = 1` and `reference = 0` | `rank_shift` | `permutation` | caller selects (`two-sided`, `greater`, `less`) |
| `adverse_shift` | Tail-weighted AUC (related to WAUC); it is not AUROC | `adverse_shift` | `permutation` | `greater` (fixed) |
| `auroc_difference` | `AUROC(candidate) - AUROC(reference)` | `auroc_difference` | `asymptotic` or `permutation` | caller selects |
| `roc_curve_difference` | Non-negative summed difference in total errors across rank thresholds | `roc_curve_difference` | `permutation` | `greater` (fixed) |
| `CIF.band(...).gof_test` | Largest weighted gap on the log-log transformed scale between the observed and predicted CIF over the evaluated grid | `cif_gof` | `wild_bootstrap` | `two-sided` (fixed) |

AUROC is the area under the receiver operating characteristic curve. `samesame` reports AUROC for `rank_shift`, not `U`, and a difference in AUROC for `auroc_difference`, not `Z` or χ². Compare the statistic, not the field name. Each test page lists the calls and statistic names used by other software. For permutation tests, `alternative` is the value passed to SciPy. Asymptotic `auroc_difference` uses the same direction with a normal approximation. `adverse_shift` and `roc_curve_difference` report `greater` because the former is one-sided by design and the latter's gap cannot be negative.

## Permutation p-values

Permutation tests compare the observed result with a permutation distribution. The observed configuration contributes to the tail count, so permutation p-values are not zero.

--8<-- "snippets/two-sample-permutation-null.txt"

Paired permutation tests swap candidate and reference predictions within each case and assume that these scores are exchangeable within each case. The asymptotic `auroc_difference` test instead tests a zero AUROC difference against a normal reference distribution. Each test page describes its statistic and alternative.

## Wild-bootstrap p-values

`CIF.band(...).gof_test(predicted)` compares the observed weighted gap on the log-log transformed scale between the Aalen-Johansen CIF and the predicted CIF with the bootstrap distribution of the corresponding weighted transformed supremum. Each replicate keeps the data fixed and applies one `Poisson(1) - 1` multiplier per subject to the observed event contributions. The `weighting` option selects equal-precision or Hall-Wellner weights.

`pvalue` is `(1 + count) / (n_bootstrap + 1)`, where `count` is the number of bootstrap suprema at least as large as `statistic`. The p-value is never zero. The band is computed from the same multipliers, and `gof_test` reuses the cached bootstrap suprema; it does not resample. Grid points with `evaluated=False` (zero standard error, CIF not strictly inside `(boundary_margin, 1 - boundary_margin)`, or fewer than `min_at_risk` subjects at risk) do not enter `statistic`; the predicted CIF must be a marginal curve of shape `(grid.size,)` and lie strictly between `0` and `1` at evaluated points.

## Test options

Permutation tests accept `seed` and `n_permutations`, plus `alternative` on directional tests. Asymptotic `auroc_difference` ignores the sampling options. `CIF.band` accepts `seed`, `n_bootstrap`, `weighting`, `boundary_margin`, `min_at_risk`, and `level`.

- `alternative` is never `None`. `rank_shift` and `auroc_difference` (asymptotic or permutation) accept `"two-sided"` (default), `"greater"`, or `"less"`. `adverse_shift` and `roc_curve_difference` take no `alternative`. `cif_gof` is always `"two-sided"`; `CIF.band` takes no `alternative`. A non-string raises `TypeError`; a mistyped string raises `ValueError`.
- `seed` defaults to `0`, so an integer seed repeats the same sampled run. Pass `seed=None` for a non-repeatable run. `seed` accepts `None`, an integer, `numpy.random.Generator`, or `numpy.random.SeedSequence`; a reused `Generator` advances between calls, so pass an integer or reuse a `SeedSequence` to repeat a run.
- `n_permutations` defaults to `9999` and must be an integer at least `1`. If it is large enough, SciPy evaluates the full index-permutation distribution: `n!` for the two-sample label permutation and `2**n` for the paired swap, where `n` is the pooled sample size or the number of cases. For the two-sample test, `n!` counts all index permutations, so each distinct group assignment repeats and the count exceeds the number of distinct splits. The paired swap counts each of the `2**n` within-case assignments once.
- `n_bootstrap` defaults to `1999` and must be an integer at least `1`; it sets the number of wild-bootstrap replicates for `CIF.band`.
- `level` sets the simultaneous band level for `CIF.band`, lies in `(0, 1)`, and defaults to `0.95`; it does not change the `gof_test` p-value.
- `weighting` selects `"equal_precision"` (default) or `"hall_wellner"` weights for the log-log transformed band and test.
- `boundary_margin` lies in `[0, 0.5)`, defaults to `0.0`, and requires `boundary_margin < estimate < 1 - boundary_margin` for evaluated grid points.
- `min_at_risk` must be an integer at least `1`, defaults to `1`, and requires at least that many subjects at risk for evaluated grid points.

## Options for large runs

`batch` limits peak memory for permutation tests. It must be an integer at least `1` or `None`; `None` processes all resamples at once. The snippet below shows a starting value for permutations.

--8<-- "snippets/permutation-batch.txt"

## Reproducibility

--8<-- "snippets/reproducibility.txt"

### Dataset tutorials

[Monitor model scores](../tutorials/monitor-credit.md), [Weight for common support](../tutorials/weight-for-common-support.md), and [Test with overlap weights](../tutorials/test-with-overlap-weights.md) download the HELOC data from OpenML; [Compare models](../tutorials/compare-scorers.md) downloads the same data. They are slower than the examples above, and the offline test run does not cover them. Each script declares its dependencies in a PEP 723 header.

--8<-- "snippets/dataset-script-note.txt"

Run a script with `uv`:

```bash
uv run python docs/code/credit/common_support_heloc.py
uv run python docs/code/credit/compare_scorers_heloc.py
```

The HELOC scripts declare Python 3.12 or later, NumPy, SciPy, scikit-learn 1.4 or later, `liac-arff`, and `samesame` 0.7.0 or later. After the 0.7.0 release, the short `uv run <script>` form builds a separate environment from these declarations and does not use `uv.lock`; until then, use the repository environment shown above.

The Prosper survival-model tutorials download the analysis-ready archive from Mendeley Data (DOI `10.17632/6r6c3fhxtd.4`). The scripts are not covered by the offline test run either. Run them from the repository root:

```bash
uv run python docs/code/credit/prosper_within_band.py
uv run python docs/code/credit/prosper_overpredict.py
uv run python docs/code/credit/prosper_underpredict.py
```

The Prosper scripts declare Python 3.12 or later, NumPy, `hazardous`, `matplotlib`, and `samesame` 0.7.0 or later. The reproducibility note above records the versions used for the printed outputs. After the 0.7.0 release, the standalone scripts resolve their own dependencies, so pin those versions if you need to reproduce a dataset tutorial output exactly.

## Repeated monitoring

For ongoing monitoring across many metrics, groups, or time windows, define the comparisons and alert policy in advance, and use a method that accounts for repeated testing.

## Design note

The frozen `TestResult` takes inspiration from [Julia `HypothesisTests.jl`](https://juliastats.org/HypothesisTests.jl/stable/) for frozen results.

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Mann and Whitney, “On a Test of Whether One of Two Random Variables Is Stochastically Larger than the Other,” *Annals of Mathematical Statistics*, 1947. The package does not implement asymptotic `rank_shift`. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` instead.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.
- Beyersmann, Di Termini, and Pauly, “Weak Convergence of the Wild Bootstrap for the Aalen–Johansen Estimator of the Cumulative Incidence Function of a Competing Risk,” *Scandinavian Journal of Statistics*, 2013.
- Lin, “Non-parametric Inference for Cumulative Incidence Functions in Competing Risks Studies,” *Statistics in Medicine*, 1997.

## Objects

::: samesame.TestResult
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- Use [Choose a test](../explanation/test-choice.md) to select a comparison.
- See the individual test references for inputs and test-specific results: [`rank_shift`](rank-shift.md), [`adverse_shift`](dsos.md), [`auroc_difference`](delong.md), [`roc_curve_difference`](venkatraman.md), and [`CIF`](cif-band.md).
