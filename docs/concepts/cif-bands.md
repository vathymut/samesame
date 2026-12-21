# CIF bands

A cumulative incidence function (CIF) gives the probability of a cause-specific
event by time `t` when other events compete with it. Monitoring one time
horizon can miss a curve that stays in range early and leaves it later.

## Competing risks

With right-censored competing-risks data, each subject has a follow-up time and
an event code. Code `0` means censored, and positive integers name causes. A
subject who has a different event is no longer at risk for the cause under
review.

The observed curve is the Aalen-Johansen estimator. One minus Kaplan-Meier is
not a competing-risks CIF: it treats competing events as censored and can
overestimate cause-specific risk. `CIF.band` uses independent right-censoring
and does not support left-truncation.

## A simultaneous band over time

A pointwise interval at each time gives less than 95% coverage when you look at
many times at once. A simultaneous band uses one critical value for the whole
grid, so all grid points are covered together at the requested `level`.

The band covers the observed CIF, not a predicted curve. `band.gof_test(predicted)`
compares a marginal predicted CIF with the observed curve over evaluated grid
points. A point enters only with a positive standard error, an interior estimate,
and enough subjects at risk. Compare the prediction with `band.estimate`,
`band.lower`, and `band.upper` to see the direction of a gap.

## How the test works

A wild bootstrap keeps the data fixed and measures ordinary variation in the
observed curve. The test compares the largest weighted gap between the observed
and predicted curves with that variation. It is two-sided. The p-value is never
zero, and `level` changes the band, not the p-value.

One band can test several predicted curves without resampling. The test
compares one portfolio-level predicted CIF with the observed curve, not
individual calibration. For repeated monitoring, define the grid, comparisons,
and alert policy in advance.

## See it in the examples

- The [tutorial forecast check](../tutorials/prosper-credit-case-study.md#forecast-band)
  shows a forecast inside the band, one too high, and one too low.
- [Monitor a CIF](../guides/monitor-cif.md) gives the task checklist.
- The [`CIF`](../reference/api.md#samesame.CIF) API entry gives exact inputs,
  grid rules, and bootstrap details.
