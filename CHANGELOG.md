# Changelog

## [Unreleased]

## [0.6.0] - 2026-12-09

### Added

- Reference page "Terminology": defines the shared terms and maps each test's null, statistic, and common names. Each test page lists the Python, R, Stata, and Julia implementations.
- Every holder exposes `.statistic` without resampling and an informative `repr` with sample sizes and weighting state.
- Public weighting value: `Weights.from_probabilities(p_candidate, p_reference, *, shrinkage=0.5, eps=1e-6)` returns `Weights`. `Weights.ess` returns a `(candidate, reference)` tuple.
- `TestResult` holds `pvalue`, `statistic`, `test_name`, and `alternative`. Equality compares all four fields.

### Changed

- **Breaking:** `TestResult.zstat` is removed. Asymptotic `DeLong` still reports `pvalue`, `statistic`, and `alternative`; the standard error and z-score are no longer exposed.
- **Breaking:** `TestResult.null` and `TestResult.auroc` are removed. The result carries inference only. Compute the permutation distribution or AUROC values outside the result when you need them.
- **Breaking:** Holders no longer expose `candidate`, `reference`, `labels`, or `weights`. The constructor and `.statistic` remain; validated data stays internal.
- **Breaking:** `DeLong.asymptotic()` and `.permutation()` default to `alternative="two-sided"`. An explicit `None` raises `ValueError`.
- `Weights.ess` is a plain `(candidate, reference)` tuple. The internal `Auroc` and `Ess` types are removed, so attribute access is gone. Unpack a pair, for example `candidate_ess, reference_ess = weights.ess`.
- Internal: one holder base, one `_prepare` path for samples and the vectorized statistic, and one permutation runner across the four tests. `DeLong` validates its alternative and delegates. Removed `PermutationPlan`, the plan runner, the single-use float-coercion helper, and duplicated statistic properties. No public API change.
- Internal: inlined the one-use two-sample pooling helper and folded the paired-AUROC carrier into the DeLong asymptotic path. Removed a migration-history API test and shared the repeated test data builders. The six-export public API is unchanged.
- Internal: removed the unused `DeLong` fixed-alternative class variable. The six-export public API is unchanged.
- Internal: folded the single-use asymptotic helper into `DeLong.asymptotic`, replaced the grouped-mass carrier with one function, and dropped redundant case counts from the rank-AUROC helper. The six-export public API is unchanged.
- The package no longer depends on scikit-learn at runtime. AUROC uses the average-rank formula internally; scikit-learn remains a test and docs dependency. Asymptotic `DeLong` values can differ from earlier releases by about `1e-16`.

- **Breaking:** Two-sample constructors now take `candidate` first and `reference` second. `MannWhitneyU` and `Dsos` replace `source`/`target` with `reference`/`candidate`. `DeLong` and `Venkatraman` use `labels, candidate, reference` (`labels` replaces `y_true`).
- **Breaking:** Two-sample holders take `*, weights: Weights | None = None`. Removed `holder.overlap()` and `permutation(..., sample_weight=...)`. Build `weights = Weights.from_probabilities(p_candidate, p_reference)` and pass `weights=` to the constructor.
- **Breaking:** Removed `effective_sample_size()` and `holder.ess`. Use `weights.ess` for weighted tests. Without weights, the effective sizes are the group sizes.
- **Breaking:** `Weights.from_probabilities()` defaults to `shrinkage=0.5` and takes `eps=1e-6`. Probabilities outside `[0, 1]` raise `ValueError`. Values within `eps` of a bound clip to `[eps, 1 - eps]` with a `UserWarning`.
- **Breaking:** `Weights` is a frozen dataclass, not a `NamedTuple`. It validates both arrays at construction (1-D, non-empty, finite, non-negative, at least one positive value) and normalizes each group to mean one. Equality compares arrays elementwise. It is unhashable. The holder validates the object at construction.
- **Breaking:** Only `DeLong` accepts `alternative`. `MannWhitneyU`, `Dsos`, and `Venkatraman` have a fixed direction.
- **Breaking:** `TestResult` replaces the free-form `extra` mapping with four fields: `pvalue`, `statistic`, `test_name`, and `alternative`.
- `TestResult` validates its invariants: `pvalue` in `[0, 1]` and a valid `alternative`. `__repr__` renders the fields directly.
- **Breaking:** `.permutation()` defaults to `seed=0` for a repeatable run. Pass `seed=None` for a non-repeatable run.
- **Breaking:** Remove `Dsos.asymptotic()`. `Dsos` is permutation-only like `MannWhitneyU` and `Venkatraman`.
- **Breaking:** `Venkatraman` reports `alternative="greater"`. It matches the `alternative` passed to SciPy. The gap is non-negative, so larger gaps count as more extreme.
- `TestResult.test_name` and `alternative` are plain `str`. `Alternative` remains an internal `StrEnum` without a custom repr.

- Clarified the null hypothesis, statistic name, and related implementations on the test reference pages. `Dsos` now records the upstream weighted AUC (WAUC) name; `Venkatraman` states that its statistic is a sum over rank thresholds; `DeLong` explains the covariance term.

- **Breaking:** Replace holder configuration and callable tests with
  explicit inference methods. Constructors take data only. Permutation-only
  tests use `.permutation(seed=..., n_permutations=..., batch=...)`.
  `DeLong` uses `.asymptotic(alternative=...)` and
  `.permutation(alternative=..., seed=..., n_permutations=..., batch=...)`.
  `Dsos` uses `.permutation(...)` only.
- **Breaking:** Remove `.run()`, `.set_permutation()`, constructor-level
  `inference`, the `.inference` property, `PermutationSettings`,
  `AsymptoticMethod`, and `test()` calls. Pass `weights` to the
  constructor. For `MannWhitneyU`, `Dsos`, and `Venkatraman`, pass only
  `seed`, `n_permutations`, and `batch` to `.permutation()`.
  `DeLong.permutation()` also takes `alternative`.

  ```python
  test = ss.MannWhitneyU(candidate, reference)
  result = test.permutation(seed=42, n_permutations=9999)
  ```

- Results are plain fields.

  Migration:

  ```python
  # old
  assert holder.ess is None
  weighted = holder.overlap(p_cand, p_ref)
  result = weighted.permutation(seed=42)
  print(result.extra["null"], result.extra["auroc"])
  # new
  weights = ss.Weights.from_probabilities(p_cand, p_ref)
  weighted = ss.MannWhitneyU(candidate, reference, weights=weights)
  result = weighted.permutation(seed=42)
  print(weights.ess)
  print(result.pvalue, result.statistic)
  # paired results report the AUROC difference
  paired = ss.DeLong(labels, candidate, reference).asymptotic()
  print(paired.statistic)
  ```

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
