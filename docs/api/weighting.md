# Weighting API

Use `source` for the reference sample and `target` for the sample under
review. Common support is the region of feature space where both `source` and
`target` have observations. [`domain_weights`][samesame.domain_weights] turns
calibrated estimates of `P(target|x)` into overlap weights, adjusting how much
each observation counts; weights cannot create overlap that is absent from the
data. Start unweighted, and check [`ess`][samesame.ess] before interpreting any
weighted p-value.

Contracts for the probability estimates — calibration under the target prior
`n_t / (n_s + n_t)`, estimation out of sample or out of fold — are on
[`domain_weights`][samesame.domain_weights] below; the reasoning is in
[Common-support weighting](../explanation/common-support-weighting.md).

| Mode | What it does | Use when |
|------|--------------|----------|
| `reweight="source"` | Reweights `source` toward `target`; `target` weights stay `1.0`. | `source` has low-overlap observations outside `target` support. |
| `reweight="target"` | Reweights `target` toward `source`; `source` weights stay `1.0`. | `target` has low-overlap observations outside `source` support. |
| `reweight="both"` (default) | Reweights both groups toward their common support. | Both groups have low-overlap regions. |

See [`domain_weights`][samesame.domain_weights] for the `shrinkage` values per
mode and the full weight formula. Worked example:
[Weight for common support](../examples/credit/weight-for-common-support.md).

## Public functions

::: samesame.domain_weights
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.ess
    options:
      show_root_heading: true
      heading_level: 3
