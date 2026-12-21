# CIF bands

A cumulative incidence function (CIF) gives the probability of a cause-specific
event by time `t` when other events compete with it. Monitoring one time
horizon can miss a curve that stays in range early and leaves it later.

## Competing risks

With right-censored competing-risks data, each subject has a follow-up time and
an event code. Code `0` means censored, and positive integers name competing
causes. A subject who has a different event is no longer at risk for the cause
under review.

The observed curve is the Aalen-Johansen estimator. One minus the
Kaplan-Meier estimator is not a competing-risks CIF: it treats competing events
as censored and can overestimate the cause-specific risk. `CIF.band` uses
independent right-censoring and does not support left-truncation.

## A simultaneous band over time

A pointwise interval at each time gives less than 95% coverage when you look at
many times at once. A simultaneous band uses one critical value for the whole
grid, so all grid points are covered together at the requested `level`.

The band covers the observed CIF, not a predicted curve. A predicted marginal CIF
is compared with the observed curve through `band.gof_test(predicted)`. Only
grid points marked in `band.evaluated` enter the band and the test. A point
needs a positive standard error, an interior estimate, and enough subjects at
risk. To find the direction of a gap, compare the prediction with
`band.estimate`, `band.lower`, and `band.upper`.

## How the test works

The band and test work on the log-log scale, `log(-log(1 - F(t)))`, which
stabilizes the variance and keeps limits inside `[0, 1]`. A wild bootstrap keeps
the data fixed and applies one `Poisson(1) - 1` multiplier per subject to the
observed event contributions. The band critical value is the empirical
quantile of the weighted bootstrap supremum.

`gof_test` computes the largest absolute weighted gap between the observed and
predicted curves over the evaluated grid. It compares that value with the cached
bootstrap suprema. The p-value is `(1 + count) / (n_bootstrap + 1)`, where
`count` is the number of suprema at least as large as the observed gap. It is
never zero.

The test is two-sided. `level` changes the band, not the p-value. The bootstrap
does not depend on the predicted curve, so one band can test several predicted
marginal curves without resampling.

The test compares one portfolio-level predicted CIF with the observed curve. It
does not test individual-level calibration. If you repeat a check across many
times, groups, or causes, define the comparisons and alert policy in advance.

## Next steps

- Run the workflow in [Monitor a CIF](../guides/monitor-cif.md) and see the
  three Prosper outcomes in [tutorial Act 4](../tutorials/prosper-credit-case-study.md#act-4).
- See the [`CIF`](../reference/api.md#samesame.CIF) and
  [`CIFBand.gof_test`](../reference/api.md#samesame.CIFBand.gof_test) API entries
  for the bootstrap details and grid rules.
