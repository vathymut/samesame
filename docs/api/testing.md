# API: Testing

Each test is a callable class. It holds data. A call runs the test. This page defines signatures and result contracts.

## Choose a test

| Test | Inputs | Question | Run |
|---|---|---|---|
| [`MannWhitneyU`](#samesame.MannWhitneyU) | `source`, `target` | Is target-over-source AUROC different from 0.5? | `()`; set resampling with `.set_permutation(...)` |
| [`Dsos`](#samesame.Dsos) | `source`, `target` | Did `target` move into the harmful high-score tail? | `()`; set resampling with `.set_permutation(...)` |
| [`DeLong`](#samesame.DeLong) | `y_true`, `candidate`, `reference` | Is candidate AUROC different from reference AUROC? | `(alternative)`; asymptotic needs no setup; permutation uses `.set_permutation(...)` |
| [`Venkatraman`](#samesame.Venkatraman) | `y_true`, `candidate`, `reference` | Do the paired ROC curves differ in shape? | `()`; set resampling with `.set_permutation(...)` |

## Run a test

1. Make holder with data.
2. Configure holder.
3. Call holder.
4. Read `pvalue`.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()

test = ss.Dsos(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
harm = test()
```

Paired tests use the same four steps.

```python
y_true = np.array([0, 0, 0, 1, 1, 1])
candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])

test = ss.DeLong(y_true, candidate, reference)
result = test(alternative="greater")
```

Asymptotic `DeLong` needs no configuration.

## Inference and permutation nulls

Sample tests compare one score between `source` and `target`. The permutation null holds scores fixed. The null shuffles group labels with `permutation_type="pairings"`.

Neither `MannWhitneyU` nor `Dsos` implements `inference="asymptotic"`. The call raises `NotImplementedError`. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` for that null.

Paired tests compare two scorers on the same labeled observations. The paired null holds labels fixed. The null holds unordered score pairs fixed. The null swaps candidate and reference within each observation with `permutation_type="samples"`.

`DeLong` uses asymptotic inference by default. The default implements the Sun and Xu covariance. The paired swap test uses `inference="permutation"`. That test takes settings from `.set_permutation(seed, n_permutations, batch)`. Default `seed` is `None`. Default `n_permutations` is `9999`. Default `batch` is `None`.

`Venkatraman` uses permutation inference by default. The package does not implement `Venkatraman(inference="asymptotic")`. The call raises `NotImplementedError`. The `.set_permutation()` call on an asymptotic holder raises `ValueError`.

Permutation calls use `scipy.stats.permutation_test`. The `batch` argument passes through unchanged. `None` processes all resamples at once. Permutation p-values use the plus-one rule `(count + 1) / (n_permutations + 1)`. Permutation p-values never equal zero exactly. A two-sided test doubles the smaller one-sided tail.

## Results

Each call returns the same frozen [`TestResult`](#samesame.TestResult). The result holds `pvalue`, `statistic`, `test_name`, `alternative`, and `extra`. The `statistic` depends on the test:

| Test | `statistic` | `test_name` | `alternative` |
|---|---|---|---|
| `MannWhitneyU` | AUROC with `source = 0` and `target = 1` | `Mann-Whitney U (permutation)` | `two-sided` |
| `Dsos` | Tail-weighted AUC; it is not AUROC | `D-SOS (permutation)` | `greater` |
| `DeLong` | `AUROC(candidate) - AUROC(reference)` | `DeLong (asymptotic)` or `DeLong (permutation)` | caller selects |
| `Venkatraman` | Non-negative summed gap between paired ROC curves | `Venkatraman (permutation)` | `two-sided` |

Permutation results carry the read-only null in `extra["null"]`. They carry the count in `extra["n_permutations"]`. Paired permutation results add per-scorer AUROC values in `extra["auroc"]`.

Asymptotic `DeLong` is deterministic. It needs no `seed`. It stores `extra["auroc"]`, `extra["se"]`, and `extra["z"]`.

A zero-variance `DeLong` comparison still returns a p-value. For `two-sided` it returns `1.0` for tied AUROC values. For decisive separation it returns `0.0` in the supported direction. It returns `1.0` in the opposite direction.

`Venkatraman` tests curve equality. It does not test superiority. Read [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) for AUROC gap and shape gap.

## Contracts and pitfalls

- **Orientation (`Dsos`):** higher scores must mark more harm. Negate scores when lower values mark worse outcomes. Decide orientation from score meaning. Decide orientation before you test.
- **Out-of-sample inputs:** derive model scores out of sample or out of fold. Derive domain probabilities out of sample or out of fold.
  --8<-- "snippets/out-of-sample-warning.txt"
- **Reproducibility:** fix `seed` and `n_permutations` for each permutation test. Report both with the result. Asymptotic `DeLong` is deterministic. `DeLong` accepts `two-sided`, `greater`, and `less`. `greater` tests higher candidate AUROC. `less` tests lower candidate AUROC.
- **Interpretation:** a small p-value supplies evidence against the null in the tested direction. A large p-value does not prove equivalence. A large p-value does not prove safety.
- **Weighting:** start unweighted. Build overlap weights with `.overlap()` for a defined overlap question.

## Design note

Holders keep steps separate. Make holder, configure holder, call holder, read `pvalue`. Configuration returns a new holder. It keeps the old holder unchanged. The design follows [infer](https://infer.netlify.app/) for steps and [HypothesisTests.jl](https://juliastats.org/HypothesisTests.jl/stable/) for holders and frozen `TestResult`.

## Next steps

- Run [Monitor model scores](../get-started/monitor-credit.md).
- Run [Compare scorers](../get-started/compare-scorers.md).
- Read [API Weighting](weighting.md).

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Mann and Whitney, “On a Test of Whether One of Two Random Variables Is Stochastically Larger than the Other,” *Annals of Mathematical Statistics*, 1947. The package does not implement asymptotic `MannWhitneyU`. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` instead.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.

## Objects

::: samesame.MannWhitneyU
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.Dsos
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.DeLong
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.Venkatraman
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.TestResult
    options:
      show_root_heading: true
      heading_level: 3
