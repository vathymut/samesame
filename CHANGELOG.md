# Changelog

## [Unreleased]

## [0.5.0] - 2026-11-30

### Added

- Callable tests: construct with data, call to run. `MannWhitneyU(source, target, inference="permutation")` and `Dsos(source, target, inference="permutation")` compare one score between two samples; `DeLong(y_true, candidate, reference, inference="asymptotic")` and `Venkatraman(y_true, candidate, reference, inference="permutation")` compare two scorers on the same labeled observations. Every permutation test uses `.set_permutation(seed, n_permutations, batch)` plus a nullary call; only `DeLong` takes `alternative` in `__call__`.
- `Venkatraman`: paired permutation test for identical ROC curves (fixed two-sided; average midranks, no jitter). Crossing curves with equal AUCs can reject. Reports `alternative="two-sided"`; the swap null passes `alternative="greater"` to `scipy` because the gap statistic is non-negative.
- Single frozen `TestResult` for every call: `pvalue`, `statistic`, `test_name`, `alternative`, plus a free `extra` slot. Permutation calls carry read-only `extra["null"]` and `extra["n_permutations"]`; paired permutation calls add `extra["auroc"]`; asymptotic `DeLong` carries `extra["auroc"]`, `extra["se"]`, `extra["z"]`.
- `batch` passthrough on every permutation call (`None` processes all resamples at once).
- Fail-fast constructors: 1-D finite non-empty scores, binary two-class `y_true`, matching lengths, and `shrinkage` in `[0, 1]` raise `ValueError` at construction.

### Changed

- **Breaking:** unified holder config. `Dsos` and `Venkatraman` now take `inference="permutation"` at construction and expose `.set_permutation(seed, n_permutations, batch)` plus a nullary `__call__`. The old `Dsos(...)(seed=...)` and `Venkatraman(...)(seed=...)` call signatures are removed; use `.set_permutation(...)()` like `MannWhitneyU` and `DeLong(inference="permutation")`.
- **Breaking:** `DeLong` asymptotic `test_name` is now `"DeLong (asymptotic)"` (was `"DeLong (Sun & Xu)"`). The Sun and Xu covariance stays the implementation; only the label changes for consistency with `"DeLong (permutation)"`.
- **Breaking:** `Dsos(inference="asymptotic")` and `Venkatraman(inference="asymptotic")` raise `NotImplementedError` on call, matching `MannWhitneyU(inference="asymptotic")`. `.set_permutation()` on any asymptotic holder raises `ValueError`.
- **Breaking:** overlap-only weighting. Constructors take no weight parameters; `.overlap(p_source, p_target, shrinkage=0.0)` is the sole weighting entry and returns a weighted copy. `.ess` (Kish) lives on the holder only and is `None` when unweighted.
- **Breaking:** `MannWhitneyU(inference="asymptotic")` is intentionally unimplemented; calling it raises `NotImplementedError` pointing to `scipy.stats.mannwhitneyu(..., method="asymptotic")`.
- Permutation nulls are vectorized (`vectorized=True`); `Dsos` integrates over the full threshold grid (`drop_intermediate=False`), which can move reported p-values slightly.
- License: MIT (was LGPL-3.0).

### Removed

- **Breaking:** the 0.4.x function API — `test_shift`, `test_harm`, `Worse`, `domain_weights`, `ImportanceWeights`, `EffectiveSampleSize`, `ReweightMode`, and the `samesame.shift` / `samesame.weights` submodules. No aliases or bridge; use the callable tests and `.overlap()`.
- Superseded ADRs 0001/0002 (preserved in git history).

## [0.4.2] - 2026-09-07

### Changed

- Better API docstrings/reference; refined monitoring guides and common-support weighting; clarified harm-test naming.
