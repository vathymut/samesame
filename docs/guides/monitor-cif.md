# Monitor a CIF

Use `CIF` with right-censored competing-risks data. `times` holds follow-up or
event times. `events` holds integer cause codes: `0` is censored, and positive
integers name causes. Independent right-censoring is allowed; left-truncation
is not supported.

Choose a strictly increasing grid of positive times no larger than the largest
observed time. Call `CIF(times, events).band(grid=grid, cause=cause)` with a
positive cause that occurs in `events`. Use `weighting="equal_precision"`
(default) or `"hall_wellner"`.

Inspect `band.evaluated`. A grid point enters only when it has a positive
standard error, an interior estimate, and enough subjects at risk. `gof_test`
warns when a prediction or estimate is non-zero at an excluded point.

Pass one marginal predicted CIF with shape `(grid.size,)` to
`band.gof_test(predicted)`. Values must lie in `[0, 1]` and strictly between 0
and 1 at evaluated points. Use `band.to_polars()` for tidy plotting rows when
the optional `samesame[frames]` extra is installed.

The test treats the forecast as fixed and compares one marginal predicted CIF
with the observed curve, not individual calibration. Define a
repeated-monitoring policy in advance.

Run the three scenarios in the [tutorial forecast check](../tutorials/prosper-credit-case-study.md#forecast-band).
Read [CIF bands](../concepts/cif-bands.md) and see the
[`CIF`](../reference/api.md#samesame.CIF) API entry.
