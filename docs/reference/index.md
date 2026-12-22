# Reference

This page defines shared terms and call conventions. Exact signatures,
defaults, validation, and edge cases are on the [API reference](api.md).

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
`TestResult` from the same bootstrap run. The [API reference](api.md) lists each
result field, statistic, method, and alternative.
