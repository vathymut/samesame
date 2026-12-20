# Confidence bands for production monitoring

The model went live months ago. Nobody has checked whether its forecast still matches the loans on the books — and waiting for month 24 means checking two years late.

A deployed default-risk model needs an ongoing answer: does its forecast still match the loans on the books? A 95% confidence band around the observed default curve turns that question into a monitoring check before every loan reaches a fixed horizon. The tutorials run that check as a three-act story: the forecast stays inside the band, leaves above it, then leaves below it. This page explains the instrument.

## Why a single time-horizon is not enough

One date, one number, no story between. A fixed-horizon classifier answers one question at one date: what is the chance of default by month 24? That is useful at origination but not enough once the model is live. Four traps wait for the single-horizon check:

**The wait.** A loan needs 24 months of history before its 24-month outcome is known. Recent loans and partial histories drop out, leaving the model unwatched for much of the portfolio.

**The blind spot.** One date cannot show whether defaults are building faster or slower between months 3 and 24. A single rate also cannot separate good ranking from a wrong default level: a classifier can order borrowers well while its predicted default rate is off.

**The prepayment effect.** A prepaid loan can no longer default. Dropping prepaid loans or treating them like ordinary exits distorts the expected default rate. A default curve has to account for that competing outcome.

**The noise problem.** A single rate without a range invites overreaction to ordinary variation. A simultaneous band gives one guardrail across all evaluated months together.

## How the band monitors a deployed model

A **default CIF** (cumulative incidence function) is the expected share of loans that default by each month on book, accounting for loans that prepay before they can default. A **95% simultaneous confidence band** is a range around the observed curve that accounts for ordinary sampling noise across all evaluated months together.

Think of the band as a control chart for the default curve. It is built from the portfolio's observed loans, not from the model, so one band can test any forecast for the same loans and be reused as updated forecasts arrive.

Run the loop on a regular cadence. These tutorials test quarterly grid points; a production check may run monthly:



1. Estimate the observed default curve from loan histories so far and build its 95% band.
2. Compare the deployed model's predicted default curve with that band at each evaluated grid point.
3. If the forecast stays inside, the data are consistent with the model. If it leaves, investigate the gap and its direction.
4. Keep the observed band and reuse it for the next forecast.

The band is a range for the observed default curve, not a prediction interval for future loans. The goodness-of-fit check holds the forecast fixed and excludes uncertainty from fitting the model, so a band exit points to a gap to investigate, not its cause.

See [`CIF.band` and the goodness-of-fit test](../reference/cif-band.md) for formulas, options, and edge cases. For the worked story, see [Monitor a default CIF](../tutorials/monitor-default-cif.md), [Catch overprediction](../tutorials/cif-overprediction.md), and [Catch underprediction](../tutorials/cif-underprediction.md).

## For statisticians

The observed curve is the Aalen–Johansen estimator of the cause-specific CIF. The 95% simultaneous band uses the log-log transformed multiplier wild bootstrap with `Poisson(1) - 1` multipliers and equal-precision weights (`hall_wellner` is also available).

`gof_test` compares the largest weighted gap on the log-log scale between the observed and predicted curves with the cached bootstrap suprema. Its p-value is `(1 + count) / (n_bootstrap + 1)` and is two-sided. It treats the forecast as fixed.

A wider band needs a larger gap before a forecast falls outside it; a narrower band lowers the trigger gap and is more sensitive to noise.

## The Prosper case study {#the-prosper-case-study}

--8<-- "snippets/prosper-sample.txt"

The shared `fit_survival_model` helper in `docs/code/credit/prosper_common.py` uses compact deterministic `SurvivalBoost` settings: 40 boosting iterations, learning rate 0.06, at most 15 leaves, at least 100 samples per leaf, one sampled horizon per observation, 24 time-grid steps, and `random_state=0`. Missing `dti` and `cscore` values stay missing; the model accepts missing features.

For speed, the helper uses `ipcw_strategy="kaplan-meier"`, which assumes censoring is independent of the covariates. `SurvivalBoost` defaults to `"alternating"`, which supports conditional censoring; use that default for production monitoring.

`predicted_default_cif` averages the per-loan default curves over monitoring rows to one portfolio-level curve and takes a cumulative maximum so the curve is non-decreasing.

Each script declares its dependencies in a PEP 723 header. See [API: Testing](../reference/testing.md#dataset-tutorials) for run commands and dependency versions, and [Reproducibility](../reference/testing.md#reproducibility) for the reproducibility record.

The three tutorials:

- [Monitor a default CIF](../tutorials/monitor-default-cif.md) establishes the baseline band on a stable holdout.
- [Catch overprediction](../tutorials/cif-overprediction.md) shows the forecast leaving the band above a calmer portfolio.
- [Catch underprediction](../tutorials/cif-underprediction.md) shows the forecast leaving the band below a portfolio with rising defaults.
