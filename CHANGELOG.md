# Changelog

## [Unreleased]

### Changed

- **Docs:** Rebuilt the documentation around two Prosper tutorials, four short task guides, a shared reference page, and a generated API page. The monitoring tutorial shows visible test calls for score and forecast checks; the model-comparison tutorial covers paired ranking and ROC tests. Both run in the separate `tutorial` dependency group. Removed the HELOC scripts, the old story tutorials, the synthetic guide scripts, and hand-written per-test reference pages. Kept the drug-relief example as an offline guide example. Updated the docs navigation, tests, and dependencies. The old docs URLs changed; the 0.7 docs remain at the `v0.7.0` tag.

## [0.7.0] - 2026-12-20

### Added

- `CIF` holds competing-risks `times` and `events` as read-only arrays. `CIF.band(...)` builds a frozen simultaneous Aalen-Johansen confidence band for one required `cause` with the log-log transformed `Poisson(1) - 1` multiplier wild bootstrap (`n_bootstrap` defaults to `1999`). The `weighting` option selects `"equal_precision"` (default) or `"hall_wellner"` weights. Its public `evaluated` mask marks grid points with positive standard error, `boundary_margin < estimate < 1 - boundary_margin`, and at least `min_at_risk` subjects at risk. `band.gof_test(predicted)` accepts a marginal predicted curve of shape `(grid.size,)` (strictly in `(0, 1)` at evaluated points) and tests a predicted cumulative incidence function against the observed curve with `test_id="cif_gof"` and `method="wild_bootstrap"`. `band.to_polars()` returns a long tidy Polars DataFrame when the optional `samesame[frames]` dependency is installed. `CIFBand` is factory-only and equality compares public fields.
- One-call functions `rank_shift`, `adverse_shift`, `auroc_difference`, and `roc_curve_difference` run one test and return one frozen `TestResult`. There are no holder objects to manage.
- Added the three Prosper default-risk monitoring tutorials using `hazardous.SurvivalBoost`, `CIF.band`, `gof_test`, and matplotlib band plots, and added `hazardous` and `matplotlib` to the docs dependencies.

### Changed

- **Breaking:** The `cif_band` function is replaced by the `CIF` model object and `CIF.band(...)`. `epsilon` is renamed `boundary_margin`, `CIFBand` exposes `cause`, and `gof_test` accepts only a marginal prediction curve. Polars output is available through `CIFBand.to_polars()` with the optional `samesame[frames]` extra.
- **Breaking:** `TestResult.test_name` is replaced by `test_id` and `method`. `test_id` is one of `"rank_shift"`, `"adverse_shift"`, `"auroc_difference"`, `"roc_curve_difference"`, or `"cif_gof"`; `method` is `"permutation"`, `"asymptotic"`, or `"wild_bootstrap"`. Equality now compares `pvalue`, `statistic`, `test_id`, `method`, and `alternative`. `statistic` must be finite.
- **Breaking:** `dsos` is renamed `adverse_shift` (the D-SOS test), `delong` is renamed `auroc_difference` (DeLong's test), and `venkatraman` is renamed `roc_curve_difference` (the Venkatraman-Begg test). `test_id` follows each function name. Literature names remain in the documentation and "Also known as" sections for discoverability.
- **Breaking:** Directional functions take `alternative` as an exact `str`. `rank_shift` and `auroc_difference` accept `"two-sided"` (default), `"greater"`, or `"less"`. `adverse_shift` and `roc_curve_difference` take no `alternative` parameter; they always report `"greater"`. `alternative` is never `None`: non-strings (including `None` and `Alternative` members) raise `TypeError`; unknown strings raise `ValueError`. `TestResult.alternative` is typed as one of the three strings.
- **Breaking:** `Alternative` is no longer exported. It remains internal. Use the `"two-sided"`, `"greater"`, and `"less"` spellings.
- **Breaking:** `Overlap` is renamed `OverlapWeights`. `OverlapWeights(candidate, reference)` validates and normalizes each group to mean one. Removed `OverlapWeights.from_weights`; build weights with `OverlapWeights.from_probs`. One type, one invariant.
- **Breaking:** `OverlapWeights.ess` returns a plain `(candidate, reference)` tuple. `Ess` is no longer exported; unpack a pair, for example `candidate_ess, reference_ess = weights.ess`.
- **Breaking:** `mann_whitney_u` is renamed to `rank_shift`. The function reports AUROC, not `U`, and `test_id` follows the function name (`"rank_shift"`). Update calls, `test_id` checks, and doc links.
- **Breaking:** Public holder classes are removed. Call `rank_shift(candidate, reference, ...)`, `adverse_shift(candidate, reference, ...)`, `auroc_difference(labels, candidate, reference, ...)`, or `roc_curve_difference(labels, candidate, reference, ...)` instead.
- **Breaking:** All functions accept their data arrays positionally or by keyword; tuning options remain keyword-only. `auroc_difference` and `roc_curve_difference` accept `labels`, `candidate`, `reference` either positionally or by keyword.
- Internal: rank and paired numerics move to private `samesame._rank_stats` and `samesame._paired_stats`. The four one-call functions validate inputs and share one `run_permutation` SciPy seam; test ids and allowed alternatives come from `samesame._types`. Public annotations use `NDArray` inputs and inline literal option types.
- Docs: align AUROC wording with the glossary, qualify the SciPy `alternative` claim, require `samesame` 0.7.0 or later in the dataset tutorials, and explain in the `rank_shift` docstrings how its AUROC relates to the Mann–Whitney U statistic and the renamed `mann_whitney_u` function.
- Docs: clarify overlap-weight probability arguments and validation bounds, state the positive AUROC label in tutorials and explanations, align the optional Polars extra name, describe `seed` behavior for reused generators, and document CIF and DeLong option edge cases.
- Docs: note that `CIF.band` uses the Lin (1997) and Beyersmann et al. (2013) plug-in standard error, not a finite-sample-corrected Aalen variance estimator, so small-sample standard errors and pointwise intervals can differ across packages.
- Docs: add a landing-page map connecting tutorials, explanations, and reference; cross-link the credit monitoring arcs; define the predicted CIF term; and simplify the weighting example output.
- Docs: correct the overprediction monitoring cohort, document input constraints for `n_permutations`, `n_bootstrap`, and `batch`, state the Polars row order and row count, and add the missing out-of-sample and Lin (1997) notes to docstrings.
- Docs: connect all tutorials through a shared credit-monitoring story, focus the default-CIF tutorials on monitoring outcomes instead of model internals, and clean up snippet imports and indentation.
- Docs: rewrite the tutorial sequence for business readers around production monitoring with 95% confidence bands, reorder the tutorial navigation and landing-page paths, and keep statistical notes for expert readers.
- Docs: add the confidence-band production monitoring explanation page and trim the confidence-band tutorials by moving shared setup and statistical details there.
- Docs: remove the repeated credit-monitoring story callout from the tutorials and simplify their links into the monitoring sequence.
- Docs: tighten tutorial and explanation prose for business readers while preserving stories, code, outputs, links, and statistical caveats.
- Docs: remove duplicate alert and recap prose, sharpen the monitoring story, and use plainer sampling-noise wording.
- Docs: rewrite every tutorial as a decision-first story — scene, question, turn, payoff — and frame the landing page and explanation openings around the same arc. Code, outputs, links, and anchors are unchanged.
- Docs: extend the story pass to all pages — narrative openings and subsection leads on the reference pages, full narrative rewrites of the explanation pages, and a recurring second-person thread through the tutorial arc. Code, outputs, tables, links, and anchors are unchanged.
- Docs: change the Prosper confidence-band tutorial grid from monthly months 12–24 to quarterly months 3, 6, 9, 12, 15, 18, 21, 24. Month 3 is not evaluated (no observed defaults by month 3), so the tutorials report 7 of 8, 0 of 8, and 1 of 8 grid points inside the band. Regenerated outputs and figures.
- Docs: note that the dataset tutorial scripts pin the unreleased `samesame` 0.7.0, and give the repository-environment run command until that release reaches PyPI.

## [0.6.0] - 2026-12-09

### Added

- Explanation page "Same data, different null": a worked contrast between a two-sided test of difference and a one-sided test of adverse shift.
- Documentation checks: offline examples run in `pytest`, the built site is crawled for broken links and anchors on pre-push, and the README test-choice table is checked against its snippet.
- `CITATION.cff` and a "How to cite" section. `scripts/release.py` keeps the citation version and release date in sync.
- Every holder exposes `.statistic` without resampling and an informative `repr` with sample sizes and weighting state.
- Public weighting value: `Overlap.from_probs(p_candidate, p_reference, *, shrinkage=0.5, eps=1e-6)` returns `Overlap`. `Overlap.ess` returns a `(candidate, reference)` tuple.
- `TestResult` holds `pvalue`, `statistic`, `test_name`, and `alternative`. Equality compares all four fields.

### Changed

- **Breaking:** `TestResult.zstat` is removed. Asymptotic `DeLong` still reports `pvalue`, `statistic`, and `alternative`; the standard error and z-score are no longer exposed.
- **Breaking:** `TestResult.null` and `TestResult.auroc` are removed. The result carries inference only. Compute the permutation distribution or AUROC values outside the result when you need them.
- **Breaking:** Holders no longer expose `candidate`, `reference`, `labels`, or the weights. The constructor and `.statistic` remain; validated data stays internal.
- **Breaking:** `DeLong.asymptotic()` and `.permutation()` default to `alternative="two-sided"`. An explicit `None` raises `ValueError`.
- `Overlap.ess` is a plain `(candidate, reference)` tuple. The internal `Auroc` and `Ess` types are removed, so attribute access is gone. Unpack a pair, for example `candidate_ess, reference_ess = weights.ess`.
- Internal: one holder base, one `_prepare` path for samples and the vectorized statistic, and one permutation runner across the four tests. `DeLong` validates its alternative and delegates. Removed `PermutationPlan`, the plan runner, the single-use float-coercion helper, and duplicated statistic properties. No public API change.
- Internal: inlined the one-use two-sample pooling helper and folded the paired-AUROC carrier into the DeLong asymptotic path. Removed a migration-history API test and shared the repeated test data builders. The six-export public API is unchanged.
- Internal: removed the unused `DeLong` fixed-alternative class variable. The six-export public API is unchanged.
- Internal: folded the single-use asymptotic helper into `DeLong.asymptotic`, replaced the grouped-mass carrier with one function, and dropped redundant case counts from the rank-AUROC helper. The six-export public API is unchanged.
- The package no longer depends on scikit-learn at runtime. AUROC uses the average-rank formula internally; scikit-learn remains a test and docs dependency. Asymptotic `DeLong` values can differ from earlier releases by about `1e-16`.

- **Breaking:** Two-sample constructors now take `candidate` first and `reference` second. `MannWhitneyU` and `Dsos` replace `source`/`target` with `reference`/`candidate`. `DeLong` and `Venkatraman` use `labels, candidate, reference` (`labels` replaces `y_true`).
- **Breaking:** Two-sample holders take `*, overlap_weights: Overlap | None = None`. Removed `holder.overlap()` and `permutation(..., sample_weight=...)`. Build `weights = Overlap.from_probs(p_candidate, p_reference)` and pass `overlap_weights=` to the constructor.
- **Breaking:** Removed `effective_sample_size()` and `holder.ess`. Use `weights.ess` for weighted tests. Without weights, the effective sizes are the group sizes.
- **Breaking:** `Overlap.from_probs()` defaults to `shrinkage=0.5` and takes `eps=1e-6`. Probabilities outside `[0, 1]` raise `ValueError`. Values within `eps` of a bound clip to `[eps, 1 - eps]` with a `UserWarning`.
- **Breaking:** `Overlap` is a frozen dataclass, not a `NamedTuple`. It validates both arrays at construction (1-D, non-empty, finite, non-negative, at least one positive value) and normalizes each group to mean one. Equality compares arrays elementwise. It is unhashable. The holder validates the object at construction.
- **Breaking:** Only `DeLong` accepts `alternative`. `MannWhitneyU`, `Dsos`, and `Venkatraman` have a fixed direction.
- **Breaking:** `TestResult` replaces the free-form `extra` mapping with four fields: `pvalue`, `statistic`, `test_name`, and `alternative`.
- `TestResult` validates its invariants: `pvalue` in `[0, 1]` and a valid `alternative`. `__repr__` renders the fields directly.
- **Breaking:** `.permutation()` defaults to `seed=0` for a repeatable run. Pass `seed=None` for a non-repeatable run.
- **Breaking:** Remove `Dsos.asymptotic()`. `Dsos` is permutation-only like `MannWhitneyU` and `Venkatraman`.
- **Breaking:** `Venkatraman` reports `alternative="greater"`. It matches the `alternative` passed to SciPy. The gap is non-negative, so larger gaps count as more extreme.
- `TestResult.test_name` and `alternative` are plain `str`. `Alternative` remains an internal `StrEnum` without a custom repr.

- Clarified the null hypothesis, statistic name, and related implementations on the test reference pages. `Dsos` now records the upstream weighted AUC (WAUC) name; `Venkatraman` states that its statistic is a sum over rank thresholds; `DeLong` explains the covariance term.
- The holder docstrings now list the references behind each method.
- Clarified what the tests do not establish: D-SOS has no fixed noninferiority margin, a non-significant D-SOS result is not evidence of no harm, and the default overlap weights limit the influence of a profile near 0 or 1 while `shrinkage=0.0` gives the full density ratio.
- Shared terms now live in [API: Testing](docs/reference/testing.md#terms), the null comparison lives in [Choose a test](docs/explanation/test-choice.md#null-hypotheses), and wording rules live in [CONTRIBUTING](CONTRIBUTING.md#terminology). `reference/terminology/` redirects to the Terms section.
- The HELOC tutorials keep to the story. The shared snippet now covers only the data and the split, and each script declares its own dependencies in a PEP 723 header, so the run command is `uv run <script>`. [API: Testing](docs/reference/testing.md#dataset-tutorials) holds the commands and the dependency notes.
- Moved "Weight for common support" from How-to to Tutorials and split it in two: [Weight for common support](docs/tutorials/weight-for-common-support.md) builds the overlap weights, and [Test with overlap weights](docs/tutorials/test-with-overlap-weights.md) uses them with the tests. `how-to/weight-for-common-support/` redirects to the first tutorial.

- **Breaking:** Replace holder configuration and callable tests with
  explicit inference methods. Constructors take data only. Permutation-only
  tests use `.permutation(seed=..., n_permutations=..., batch=...)`.
  `DeLong` uses `.asymptotic(alternative=...)` and
  `.permutation(alternative=..., seed=..., n_permutations=..., batch=...)`.
  `Dsos` uses `.permutation(...)` only.
- **Breaking:** Remove `.run()`, `.set_permutation()`, constructor-level
  `inference`, the `.inference` property, `PermutationSettings`,
  `AsymptoticMethod`, and `test()` calls. Pass `overlap_weights` to the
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
  weights = ss.Overlap.from_probs(p_cand, p_ref)
  weighted = ss.MannWhitneyU(candidate, reference, overlap_weights=weights)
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
