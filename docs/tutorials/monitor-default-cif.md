# Tutorial: Monitor a default CIF

Act one opens on a quiet day. You watch the live default model. Loans enter the book. Some borrowers prepay. Some default. The mix keeps changing under the model.

You face a patience problem. A loan needs 24 months on book before its 24-month outcome exists. Wait for every loan, and the answer arrives two years after the mistake. Watch quarter by quarter, and the mistake shows itself early — if you build the right instrument.

That instrument is a 95% confidence band around the default curve observed in the portfolio's own loans. Compare the deployed model's predicted default curve with that band at each quarterly grid point. If the forecast stays inside the band, the observed data are consistent with the model. If it leaves, the gap is large enough to investigate before all 24-month outcomes exist.

**Decision:** does the live forecast still match the loans on the books?

A **default CIF** (cumulative incidence function) is the expected share of loans that default by each month on book, accounting for loans that prepay before they can default. A **95% simultaneous confidence band** is a range around the observed curve that accounts for ordinary sampling noise across all evaluated months together.

## Why a single time-horizon is not enough {#why-a-survival-model-helps-monitoring}

A fixed-horizon classifier gives one probability at one date. A live portfolio cannot wait for every loan to reach month 24: recent loans and partial histories drop out, gaps between months stay hidden, and prepayment can distort the default rate.

Think of the band as a control chart for the default curve. The control chart does not wait for the story to end. It flags the chapter where the plot turns.

See [Confidence bands for production monitoring](../explanation/confidence-band-monitoring.md) for the full rationale, statistics, and case-study setup.

--8<-- "snippets/prosper-monitoring-brief.txt"

## 1. Set aside a calm monitoring sample {#1-hold-out-a-monitoring-sample}

Use 75% of the 2009–2010 36-month loans to fit the model and hold out the other 25% for monitoring. Both groups come from the same stable origination period, so this baseline checks whether the model matches that portfolio. The split uses a fixed seed, so every run uses the same loans. In production, build the band from the whole portfolio's observed histories.

```python
import numpy as np
from prosper_common import load_prosper

--8<-- "code/credit/prosper_within_band.py:within-load"

--8<-- "code/credit/prosper_within_band.py:within-split"
```

Run the full script: `uv run python docs/code/credit/prosper_within_band.py`.

--8<-- "snippets/dataset-script-note.txt"

## 2. Hear the model's default forecast {#2-fit-the-survival-model-and-predict-defaults}

Fit the model on the development rows, predict a default curve for each loan, and average those curves into one portfolio forecast on a quarterly grid: months 3, 6, 9, 12, 15, 18, 21, and 24. Model settings are in [the Prosper case study](../explanation/confidence-band-monitoring.md#the-prosper-case-study).

```python
import numpy as np
from prosper_common import fit_survival_model, predicted_default_cif

--8<-- "code/credit/prosper_within_band.py:within-grid"

--8<-- "code/credit/prosper_within_band.py:within-model"
```

## 3. Draw the band around what actually happened {#3-compare-the-forecast-with-the-observed-defaults}

`CIF.band` estimates the observed default curve and builds the 95% simultaneous band on the quarterly grid, months 3 to 24. Month 3 drops out of the test: no monitoring loan defaulted by month 3, so the observed estimate is 0, its standard error is 0, and the band is zero-width at 0. The band still returns all eight grid points; `band.evaluated` marks the seven tested ones. `band.gof_test(predicted)` tests whether the deployed forecast differs from the observed curve across evaluated months. It is two-sided, so it catches a forecast that is too high or too low.

The observed band is reusable: test a new forecast for the same loans against it without rebuilding the band.

```python
import samesame as ss

--8<-- "code/credit/prosper_within_band.py:within-band"
```

Expected output:

```text
Development loans: 5741
Monitoring loans: 1914
Predicted inside band: 7/8
Default CIF at 12 months: observed=0.052, predicted=0.048
Default CIF at 24 months: observed=0.109, predicted=0.120
GOF p-value: 0.2710, statistic: 1.72
```

### A healthy result: the forecast stays inside the band {#what-the-result-means-for-a-lender}

Silence, in this act, is the good news. At 12 months, 5.2% of monitoring loans had defaulted against 4.8% predicted. At 24 months, 10.9% had defaulted against 12.0% predicted. All seven evaluated quarterly points (months 6 to 24) sit inside the 95% band. The script counts 7 of 8 grid points: at month 3 the zero-width band sits at 0 and the positive prediction falls outside it. The goodness-of-fit p-value is 0.2710, above the usual 0.05 alert threshold. On this holdout, the observed and predicted curves are consistent.

The quiet result buys two things: a baseline, and a reusable band. Keep both. The band is a range for the observed default curve, not a prediction interval for future loans. A forecast inside it is consistent with the data, not proof of correctness. Borrower ranking and individual loan calibration remain separate checks. See [CIF.band and goodness-of-fit test](../reference/cif-band.md) for formulas and options.

![Observed and predicted default CIF with the 95% simultaneous band for a within-vintage holdout.](../assets/prosper_within_band.svg)

## Next: when the forecast leaves the band {#next-steps}

A band that has never flagged a forecast miss is only half the story. Calm holdouts flatter every model. Conditions change. Then the same forecast leaves the band — one direction at a time.

- **Act two:** [Catch overprediction](cif-overprediction.md) when the forecast sits too high for a calmer portfolio.
- **Act three:** [Catch underprediction](cif-underprediction.md) when defaults run hotter than predicted.
- See [`CIF.band`](../reference/cif-band.md) for the formula and [`API: Testing`](../reference/testing.md) for shared result fields.
