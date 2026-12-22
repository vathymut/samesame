# Monitor a CIF

A cumulative incidence function (CIF) gives the probability of a cause-specific
event by time `t` when other events compete with it. Monitoring one horizon can
miss a curve that stays in range early and leaves it later.

## Build the band

Use `CIF` with right-censored competing-risks data. `times` holds follow-up or
event times. `events` holds integer cause codes: `0` is censored, and positive
integers name causes. Independent right-censoring is allowed; left-truncation is
not supported.

The observed curve is the Aalen-Johansen estimator. One minus Kaplan-Meier is
not a competing-risks CIF: it treats competing events as censored and can
overestimate cause-specific risk.

Choose a strictly increasing grid of positive times no larger than the largest
observed time. Call `CIF(times, events).band(grid=grid, cause=cause)` with a
positive cause that occurs in `events`. Use `weighting="equal_precision"`
(default) or `"hall_wellner"`.

Inspect `band.evaluated`. A grid point enters only when it has a positive
standard error, an interior estimate, and enough subjects at risk.

## Test a prediction

Pass one marginal predicted CIF with shape `(grid.size,)` to
`band.gof_test(predicted)`. Values must lie in `[0, 1]` and strictly between 0
and 1 at evaluated points. `gof_test` warns when a prediction or estimate is
non-zero at an excluded point. Use `band.to_polars()` for tidy plotting rows
when the optional `samesame[frames]` extra is installed.

The band covers the observed CIF, not a predicted curve. A pointwise interval at
each time gives less than 95% joint coverage when you look at many times at
once; the simultaneous band covers the whole grid at the requested `level`.
Compare the prediction with `band.estimate`, `band.lower`, and `band.upper` to
see the direction of a gap.

## What the test claims

A wild bootstrap measures variation in the observed curve while keeping the data
fixed. The test compares the largest weighted gap between the observed and
predicted curves with that variation. It is two-sided. The p-value is never
zero, and `level` changes the band, not the p-value.

The test holds the predicted CIF fixed and compares one marginal curve with the
observed curve. It does not test individual calibration. One band can test
several predicted curves without resampling. For repeated monitoring, define
the grid, comparisons, and alert policy in advance.

Run the three scenarios in the [tutorial forecast check](../tutorials/prosper-credit-case-study.md#forecast-band).
See the [`CIF`](../reference/api.md#samesame.CIF) API entry for exact inputs and
bootstrap details.
