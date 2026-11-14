# Common-support weighting

When `source` and `target` differ in composition, not just in scores, an
unweighted comparison answers a question no one asked: it counts every
observation equally, including `target` observations with no counterparts in
`source`. That invites a skeptical follow-up: *is the alarm driven by the
region both groups share, or by observations the other group never sees?*
Common-support weighting turns that follow-up into a test — see
[Weight for common support](../examples/credit/weight-for-common-support.md)
for the worked credit example.

## What common support is

The **common support** is the region of feature space where both `source` and
`target` have observations. A calibrated domain classifier estimates each
observation's domain-classifier probability `P(target|x)`;
[`domain_weights`][samesame.domain_weights]
converts those estimates into overlap weights, down-weighting observations in
regions the other group rarely reaches. The `reweight` mode selects which
population defines the comparison — `source`, `target`, or `both` (`"both"`
is the symmetric common-support choice). Modes, weight formulas, and
`shrinkage` values are documented in the
[Weighting API](../api/weighting.md); [`ess`][samesame.ess], Kish's effective
sample size (ESS), reports how many observations the reweighted sample is
worth.

## Overlap must be estimated, not assumed

The weights are only as good as the domain probabilities behind them, so two
rules apply:

- **Exclude features that define the comparison.** A hard cutoff used to form
  the groups (a risk threshold, say) puts them on disjoint supports by
  construction. A domain classifier fit on that feature recovers the rule
  perfectly — domain AUC `1.000`, probabilities pushed to the extremes of
  `0` and `1` — and
  reports zero overlap where the real question is how much overlap remains on
  the other features. Fit the domain classifier on features that do not
  define the split.
- **Calibrate out of sample or out of fold**, so no row's probability sees its
  own group label. One way to do this is `CalibratedClassifierCV` wrapped in
  `cross_val_predict`, as in the worked example.
  `domain_weights` treats the probabilities as calibrated under the target
  prior `n_t / (n_s + n_t)` implied by the array sizes; adjust the posterior
  odds first if they were calibrated under a different prior.

Domain probabilities build the weights; the scores being tested stay separate.

--8<-- "snippets/out-of-sample-warning.txt"

## Weighting trades bias for variance

Down-weighting removes observations outside shared regions, which removes
composition bias from the comparison — but it also discards information.
When ESS collapses far below `n`, the weighted p-value grows because of
lost precision, not because the groups agree. A larger weighted p-value
alongside a collapsed ESS is an artifact, not reassurance. Report `ESS/n`
next to every weighted p-value; a surviving small p-value at a healthy ESS is
the strong result.

## How it fits

`domain_weights` does not change the testing procedure: `harm_pvalue` still
holds scores fixed and permutes group labels, with the weights applied inside
the statistic (see [How the harm test works](harmful-shift-statistic.md)).
Weighting
answers *where* the shift lives: a surviving alarm rules out differences in
feature composition on the weighted features alone, while a softened alarm
points to the unmatched region. Both are informative; interpret neither
without the ESS check.
