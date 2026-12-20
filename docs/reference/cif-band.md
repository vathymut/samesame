# CIF band and goodness-of-fit test

Put the forecast on trial against the loans themselves. First build the band — the range of ordinary noise around what actually happened. Then ask whether the predicted curve stays inside it. `CIF.band` runs both acts.

Use `CIF` with right-censored competing-risks data, then call `CIF.band(...)` to build a simultaneous confidence band for one cause. Call `band.gof_test(predicted)` to compare a marginal predicted cumulative incidence function (CIF) with the observed curve without running the bootstrap again. Call `band.to_polars()` to convert the band to a long tidy Polars DataFrame for plotting.

The observed curve is the Aalen-Johansen estimator of the cause-specific CIF. The simultaneous band uses the log-log transformed multiplier wild bootstrap of Lin (1997) and Beyersmann, Di Termini, and Pauly (2013).

| | |
|---|---|
| Question | Does the predicted CIF match the observed competing-risks CIF over the evaluated grid? |
| Inputs | `CIF(times, events)` with `0` = censored and positive integers = causes; `grid`, `cause`, and `predicted` for `gof_test` |
| Run | `cif = CIF(times, events)`, `band = cif.band(...)`, then `result = band.gof_test(predicted)` |
| `band` fields | `grid`, `estimate`, `lower`, `upper`, `level`, `weighting`, `cause`, `evaluated` |
| `statistic` | Largest weighted gap on the log-log transformed scale over the evaluated grid |
| `test_id` | `cif_gof` |
| `method` | `wild_bootstrap` |
| `alternative` | `two-sided` (fixed; no parameter) |

In this example, `times` holds each subject's follow-up or event time. In `events`, `1` is the cause under review (`cause=1`), `2` is a competing cause, and `0` marks a censored subject. The example also calls `band.to_polars()`, which needs the optional `samesame[frames]` extra (see [Tidy Polars output](#tidy-polars-output)).

```python
import numpy as np
import samesame as ss

times = np.array([1.0, 2.0, 2.5, 3.0, 4.0, 5.0])
events = np.array([1, 2, 1, 0, 1, 2])
grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

cif = ss.CIF(times, events)
band = cif.band(
    grid=grid,
    cause=1,
    weighting="equal_precision",
    seed=np.random.default_rng(12345),
    n_bootstrap=9999,
)
predicted = np.full(grid.size, 0.1)
result = band.gof_test(predicted)
print(f"p-value={result.pvalue:.3f}, statistic={result.statistic:.3f}")
print(f"last grid: lower={band.lower[-1]:.3f}, upper={band.upper[-1]:.3f}")
print(band.to_polars().shape)
```

Expected output:

```text
p-value=0.001, statistic=4.366
last grid: lower=0.248, upper=0.932
(15, 7)
```

The constant prediction of `0.1` is far below the observed cause-1 CIF. The small p-value rejects that prediction over the evaluated grid. At the last grid time (`5.0`), the simultaneous band is `[0.248, 0.932]`, which excludes `0.1`. All five grid points are evaluated in this example; inspect `band.evaluated` when some grid points are excluded.

`result.test_id` is `"cif_gof"` and `result.method` is `"wild_bootstrap"`. A small p-value indicates a gap between the observed and predicted curves over the evaluated grid; the band and plotted curves show where and in which direction a forecast departs.

## Null and statistic

The null hypothesis is that the cause-specific CIF equals the predicted CIF over the evaluated grid. The test is two-sided. `events` uses integer cause codes: `0` means right-censored, and positive integers name competing causes. `cause` is required and selects the cause to estimate. Pass it explicitly so you cannot run the test on cause `1` by accident.

The Aalen-Johansen estimator handles competing events. Treating competing events as censored would estimate the wrong quantity.

`gof_test` accepts a single marginal predicted CIF with shape `(grid.size,)`. Average subject-level predictions before calling it, for example `predicted = subject_predictions.mean(axis=0)`.

The test uses the log-log transformation

`phi(x) = log(-log(1 - x))`, for `0 < x < 1`.

Only grid points with positive standard error, `boundary_margin < estimate < 1 - boundary_margin`, and at least `min_at_risk` subjects at risk are evaluated; they are marked `True` in `band.evaluated`. Other grid points stay in the returned band with a zero-width interval at the estimate but are omitted from the statistic and the bootstrap critical value. If every grid point is excluded, `CIF.band` raises `ValueError`.

Choose `grid` to cover the planned interior interval before calling `CIF.band`, for example times at or after the first observed event for the cause and before too few subjects remain at risk. Use `band.evaluated` to see which times were actually tested. Use the explicit `boundary_margin` and `min_at_risk` options for data-driven stabilization; they tighten the evaluated set reproducibly without hiding the rule. There is no universal threshold, so check `band.evaluated` and record the options alongside the result.

`gof_test` requires the predicted marginal CIF to lie strictly between `0` and `1` at evaluated grid points. `gof_test` takes only `predicted` and cannot change the grid. If the predicted CIF is not strictly between `0` and `1` at evaluated grid points, rebuild the band with `CIF.band` on a grid of interior times, then call `gof_test` on the new band. A non-zero predicted CIF or observed estimate at a grid point with `evaluated=False` emits a `UserWarning`; points marked `False` are omitted from the test.

Let `se(t)` be the plug-in standard error from the Lin (1997) and Beyersmann et al. (2013) event-contribution representation used by the band and test, and

`rho^2(t) = n * se(t)^2 / (1 - F_hat(t))^2`.

`se(t)` is not a finite-sample-corrected Aalen variance estimator. Some other software uses finite-sample corrections (for example, `scikit-survival` with `var_type="Aalen"`) and can report different small-sample standard errors and pointwise intervals. The standard errors agree asymptotically.

The two weight families are:

- `weighting="equal_precision"` (default): `g1(t) = -log(1 - F_hat(t)) / sqrt(rho^2(t))`
- `weighting="hall_wellner"`: `g2(t) = -log(1 - F_hat(t)) / (1 + rho^2(t))`

`statistic` is the largest absolute value of

`sqrt(n) * g(t) * {phi(F_hat(t)) - phi(F_pred(t))}`

over evaluated grid points. Its scale and emphasis across grid times depend on `weighting`.

## Wild bootstrap

Each bootstrap replicate keeps the data fixed and draws one `Poisson(1) - 1` multiplier per subject. The multiplier scales the subject's observed event contribution to the CIF process. The replicate supremum is standardized on the same log-log scale as the statistic for the selected `weighting` family. `gof_test` compares the observed weighted transformed supremum with the cached bootstrap suprema:

`pvalue = (1 + number of bootstrap suprema at least statistic) / (n_bootstrap + 1)`.

The p-value is never zero. `n_bootstrap` defaults to `1999`; use it to set the number of replicates and `seed` for a repeatable run. Only `Poisson(1) - 1` multipliers are implemented; standard-normal multipliers are out of scope.

## Band and repeated tests

Build the band once. Put every new forecast on trial against it. `CIF.band` returns a frozen `CIFBand` with `grid`, `estimate`, `lower`, `upper`, `level`, `weighting`, `cause`, and `evaluated`. The class is factory-only: create bands with `CIF.band`. The simultaneous band is

`1 - (1 - F_hat(t))^{exp(± q / (sqrt(n) * g(t)))}`

back-transformed from the log-log scale and clipped to `[0, 1]`, where `q` is the empirical `level` quantile of the bootstrap suprema over evaluated grid points.

All public arrays are read-only, and `CIF` stores read-only copies of `times` and `events`. Equality compares public fields. The band class is intentionally unhashable because it holds arrays.

The bootstrap maxima depend on the data, `cause`, `grid`, `weighting`, `boundary_margin`, `min_at_risk`, `seed`, and `n_bootstrap`, not on `predicted`. A band can be built once and `band.gof_test(predicted)` called for several predicted curves. Each call validates `predicted` and compares it with the cached bootstrap maxima. `gof_test` does not resample.

## Tidy Polars output

`band.to_polars()` returns a long tidy Polars DataFrame for plotting. Install the optional dependency with:

```bash
python -m pip install "samesame[frames]"
```

Rows are ordered by grid time. Each grid point yields three rows with `curve` equal to `"estimate"`, `"lower"`, or `"upper"`. The columns are `time`, `curve`, `value`, `evaluated`, `cause`, `level`, and `weighting`, for `3 * grid.size` rows.

## Edge cases

- `times` and `events` must be non-empty 1-D arrays of the same length. `times` must be positive and finite. `grid` must be positive, finite, strictly increasing, and no larger than `max(times)`. Choose the grid itself to set the evaluation times.
- `events` must contain non-negative integer cause codes. `cause` must be a positive integer that occurs in `events`.
- `weighting` must be `"equal_precision"` or `"hall_wellner"`.
- `boundary_margin` must lie in `[0, 0.5)` and defaults to `0.0`; it requires `boundary_margin < estimate < 1 - boundary_margin` for evaluated points.
- `min_at_risk` must be an integer at least `1` and defaults to `1`; it requires at least that many subjects at risk for evaluated points.
- `predicted` must be finite, be a marginal curve of shape `(grid.size,)`, lie in `[0, 1]`, and be strictly in `(0, 1)` at evaluated grid points. A curve that decreases over the grid emits a `UserWarning`; the test still runs.
- `level` must be in `(0, 1)` and defaults to `0.95`.
- `n_bootstrap` must be an integer at least `1` and defaults to `1999`.
- `CIF.band` uses `Poisson(1) - 1` multipliers only. Standard-normal multipliers are not implemented.
- `to_polars()` requires the optional `samesame[frames]` extra; the base install does not include Polars.

## Also known as

- Aalen-Johansen cumulative incidence band
- Wild-bootstrap simultaneous confidence band for a competing-risk CIF
- Goodness-of-fit test for a predicted cumulative incidence function

## References

- Beyersmann, J., Di Termini, S., and Pauly, M. (2013). Weak convergence of the wild bootstrap for the Aalen-Johansen estimator of the cumulative incidence function of a competing risk. *Scandinavian Journal of Statistics*, 40(3), 387-402.
- Lin, D. Y. (1997). Non-parametric inference for cumulative incidence functions in competing risks studies. *Statistics in Medicine*, 16(8), 901-910.

::: samesame.CIF
    options:
      show_root_heading: true
      heading_level: 3

::: samesame.CIFBand
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- Monitor a deployed default-risk model with confidence bands in the Prosper tutorials: [Monitor a default CIF](../tutorials/monitor-default-cif.md), [Catch overprediction](../tutorials/cif-overprediction.md), and [Catch underprediction](../tutorials/cif-underprediction.md).
- See [API: Testing](testing.md) for shared inputs and result fields.
- Use [Choose a test](../explanation/test-choice.md) to match the test to your decision.
