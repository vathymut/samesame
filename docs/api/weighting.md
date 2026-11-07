# Weighting API

Use `source` for the reference sample and `target` for the sample under
review. Common support is the region of feature space where both `source` and
`target` have observations. Reweighting adjusts how much each observation
counts; it cannot create overlap that is absent from the data. Start
unweighted, and check [`ess`][samesame.ess] before interpreting any weighted
p-value.

Pass calibrated out-of-sample or out-of-fold estimates of `P(target|x)`.
`domain_weights` treats these probabilities as calibrated under the target
prior `n_t / (n_s + n_t)` implied by the array sizes; adjust posterior odds
first if they were calibrated under a different prior. Model-based scores or
weights computed in sample on the tested observations invalidate the downstream
permutation test.

| Mode | What it does | Use when |
|------|--------------|----------|
| `reweight="source"` | Reweights `source` toward `target`; `target` weights stay `1.0`. | `source` has low-overlap observations outside `target` support. |
| `reweight="target"` | Reweights `target` toward `source`; `source` weights stay `1.0`. | `target` has low-overlap observations outside `source` support. |
| `reweight="both"` (default) | Reweights both groups toward their common support. | Both groups have low-overlap regions. |

With `reweight="both"`, `shrinkage=0.5` gives symmetric common-support overlap
weights; `shrinkage=1.0` gives uniform weights. With `reweight="source"` or
`reweight="target"`, `shrinkage=0.0` gives the unshrunk density ratio. See
[`domain_weights`][samesame.domain_weights] for the full formula.

Worked example: [Weight for common support](../examples/credit/weight-for-common-support.md).

## Public functions

::: samesame.domain_weights
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.ess
    options:
      show_root_heading: true
      heading_level: 3
