# Testing API

Each test compares one score per observation across two samples: a reference
(`source`) and a sample under review (`target`). `shift_pvalue` is a two-sided
screen for rank-based discrimination — do target scores tend to rank above or
below source scores? `harm_pvalue` is a focused one-sided test for movement
toward the high-score (harmful) tail; negate scores first when lower values
mean worse outcomes.

| Function | Question / Role | Statistic / Output |
|---|---|---|
| [`ss.shift_pvalue(source, target, ...)`](#samesame.shift_pvalue) | Do the scores discriminate between groups in either direction? | Two-sided ROC AUC p-value |
| [`ss.harm_pvalue(source, target, ...)`](#samesame.harm_pvalue) | Did target move toward the high-score (harmful) tail? | One-sided weighted-AUC p-value |
| [`ss.domain_weights(source, target, ...)`](weighting.md#samesame.domain_weights) | Reweight calibrated `P(target\|x)` toward common support | `(w_source, w_target)` arrays |
| [`ss.ess(weights)`](weighting.md#samesame.ess) | How many effective observations remain after weighting? | Kish's ESS `(sum w)² / sum w²` |

Start unweighted. Reach for weights only when poor overlap is a real
concern — see [Weighting](weighting.md). For guidance on which test to use,
see [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md). For the
weighted-AUC statistic, see
[How the harm test works](../explanation/harmful-shift-statistic.md).

## Public functions

::: samesame.shift_pvalue
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.harm_pvalue
    options:
      show_root_heading: true
      heading_level: 3
