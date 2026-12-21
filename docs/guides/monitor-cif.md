# Monitor a CIF

Use `CIF` with right-censored competing-risks data. `times` holds follow-up or
event times. `events` holds integer cause codes: `0` is censored, and positive
integers name causes. Independent right-censoring is allowed; left-truncation
is not supported.

Choose a strictly increasing grid of positive times no larger than the largest
observed time. Call `CIF(times, events).band(grid=grid, cause=cause)` with a
positive cause that occurs in `events`. The band covers the observed
Aalen-Johansen CIF for that cause. Use `weighting="equal_precision"` (default)
or `"hall_wellner"`.

Inspect `band.evaluated`. A grid point enters the band and the test only when
it has a positive standard error, an interior estimate, and enough subjects at
risk. If some points are excluded, `gof_test` warns when the prediction or
estimate is non-zero at those points.

Pass one marginal predicted CIF with shape `(grid.size,)` to
`band.gof_test(predicted)`. Values must lie in `[0, 1]` and strictly between 0
and 1 at evaluated points. The test is two-sided. The statistic is the largest
absolute weighted gap on the log-log scale. Read the gap direction by comparing
`predicted` with `band.estimate`, `band.lower`, and `band.upper`.

The p-value is `(1 + count) / (n_bootstrap + 1)` and is never zero. `level`
changes the band, not the p-value. The test reuses the band's bootstrap, so one
band can test several predicted curves.

Use `band.to_polars()` for tidy plotting rows when the optional
`samesame[frames]` extra is installed. The test compares one marginal predicted
CIF with the observed curve; it does not test individual-level calibration.
Define a repeated-monitoring policy in advance.

Run the workflow on Prosper in [tutorial Act 4](../tutorials/prosper-credit-case-study.md#act-4).
Read [CIF bands](../concepts/cif-bands.md) for the method, and see the
[`CIF`](../reference/api.md#samesame.CIF) API entry.
