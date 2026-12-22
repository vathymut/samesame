# Reference

This page defines naming and call conventions. Exact signatures, defaults,
validation, and edge cases are on the [API reference](api.md).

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

Competing-risks terms, including CIF, Aalen-Johansen, and wild bootstrap, are
in [Monitor a CIF](../guides/monitor-cif.md).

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
