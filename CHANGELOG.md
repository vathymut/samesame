# Changelog

All notable changes to `samesame` are documented here.

## [Unreleased]

### Added

- `ess(weights: NDArray[np.float64]) -> float` for Kish's effective sample size
  `(sum w)² / sum w²`, raising `ValueError` on non-1-D, empty, non-finite,
  negative, or all-zero weights.
- How-to guides for interpreting p-values (`docs/how-to/interpret-pvalues.md`)
  and deciding when to reweight (`docs/how-to/when-to-weight.md`), plus
  explanations on benign versus harmful shift
  (`docs/explanation/benign-vs-harmful-shift.md`) and score selection
  (`docs/explanation/iris-four-scores.md`).

### Changed

- **Breaking:** replace `test_shift` and `test_harm` with `shift_pvalue` and
  `harm_pvalue`, returning the permutation p-value directly as a `float`
  (`ShiftResult` and `HarmfulShiftResult` are removed).
- **Breaking:** `harm_pvalue` always tests movement toward higher scores and
  drops `worse` (`Worse` is removed; negate scores when lower values mean more
  harm).
- **Breaking:** `domain_weights(source, target, *, reweight='both', shrinkage=0.5)`
  takes `source` and `target` positionally and returns a `(source, target)`
  weight tuple accepted directly by `shift_pvalue` and `harm_pvalue`
  (`ImportanceWeights`, `EffectiveSampleSize`, and `ReweightMode` are removed;
  use `ess(weights)` for effective sample size).
- **Breaking:** public functions require 1-D `NDArray[np.float64]` inputs, and
  `rng` accepts `np.random.Generator | int | None` (`Seed` and `RandomState`
  support are removed).
- **Breaking:** consolidate all public functions in `samesame` (`shift`,
  `weights`, `_permutation`, and `_statistics` submodules are removed).

## [0.4.2] - 2026-09-07

### Changed

- Improved the public API docstrings and reference documentation.
- Refined the monitoring guides and examples, including common-support weighting.
- Clarified the naming of the harmful-shift test in the test suite.
