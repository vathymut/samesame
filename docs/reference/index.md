# Reference

This page defines shared terms, call conventions, and result fields. Exact
signatures, defaults, validation, and edge cases are on the
[API reference](api.md).

## Terms

| Term | Meaning |
|---|---|
| `candidate` | The sample or model under review. |
| `reference` | The baseline sample, model, or distribution. |
| Score | A numeric value for one observation. A score is not an outcome. |
| `labels` | Known binary outcome for each case in a paired test: `0` or `1`. |
| Adverse shift | A move toward worse outcomes in the `candidate` sample. |
| `overlap_weights` | Mean-normalized overlap weights for shared support. |
| `events` | Integer cause codes for competing risks: `0` is censored; positive integers name causes. |
| CIF | Cumulative incidence function: the probability of a cause-specific event by time `t` in the presence of competing risks. |
| Predicted CIF | A marginal predicted cumulative incidence curve of shape `(grid.size,)`, for example averaged over case-level predictions. |
| `CIF.band` | Simultaneous wild-bootstrap confidence band for one cause-specific Aalen-Johansen CIF. |
| Aalen-Johansen | Non-parametric competing-risks CIF estimator. It differs from one minus Kaplan-Meier when competing events exist. |
| Wild bootstrap | Multiplier resampling with fixed data and zero-mean, variance-one weights. `CIF.band` uses `Poisson(1) - 1` weights. |

Other software uses different names. In domain-shift work, `target` or `test`
means `candidate`, and `source`, `control`, or `training` means `reference`. In
supervised learning, `target` can also mean the outcome; this package calls that
`labels`.

## Call conventions

Two-sample functions use `(candidate, reference)` order. Paired functions use
`(labels, candidate, reference)` order. Data arrays can be passed positionally
or by keyword; tuning options and `CIF.band` arguments are keyword-only.

All functions validate their inputs. Tests return a frozen `TestResult`.
`CIF.band` returns a frozen `CIFBand`; call `band.gof_test(predicted)` to get a
`TestResult` from the same bootstrap run.

## TestResult

| Field | Meaning |
|---|---|
| `pvalue` | Probability of a statistic at least as extreme as the observed one, under the test's null and alternative. |
| `statistic` | Observed measure. Its meaning depends on the test. |
| `test_id` | Test that produced the result. |
| `method` | Inference method: `permutation`, `asymptotic`, or `wild_bootstrap`. |
| `alternative` | Direction used to assess the statistic. |

Equality compares all five fields.

## Results by test

| Test | `statistic` | `test_id` | `method` | `alternative` |
|---|---|---|---|---|
| `rank_shift` | AUROC with `candidate` labeled 1 | `rank_shift` | `permutation` | Caller selects |
| `adverse_shift` | Tail-weighted AUC, not AUROC | `adverse_shift` | `permutation` | `greater` fixed |
| `auroc_difference` | `AUROC(candidate) - AUROC(reference)` | `auroc_difference` | `asymptotic` or `permutation` | Caller selects |
| `roc_curve_difference` | Non-negative sum of absolute gaps in total errors across rank thresholds | `roc_curve_difference` | `permutation` | `greater` fixed |
| `CIF.band(...).gof_test` | Largest absolute weighted gap on the log-log scale over evaluated grid points | `cif_gof` | `wild_bootstrap` | `two-sided` fixed |

## Shared rules

Permutation and wild-bootstrap p-values count the observed configuration and
are never zero. Asymptotic `auroc_difference` uses a normal approximation and
ignores the resampling options; a boundary case can report a boundary p-value.
`seed` defaults to `0`, and a reused `Generator` advances between calls. Exact
defaults for `seed`, `n_permutations`, `n_bootstrap`, and `batch` are in the
API signatures.
