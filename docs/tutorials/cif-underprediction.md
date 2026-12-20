# Tutorial: Catch underprediction

Act two crossed the band upward: a stress-era model forecast too much default for a calmer portfolio in [Catch overprediction](cif-overprediction.md). You saw too much caution cost money. Now meet the opposite error. Too little caution costs the lender.

Act three is the mirror image — the direction that keeps lenders awake. A model developed on the calm 2009–2010 vintages meets 2011 originations. Defaults run hotter than it predicted. The 2011 cohort is riskier than the training years. The forecast falls below the 95% band.

This is the **underprediction alert**: the deployed forecast leaves the band below the observed curve. Defaults and losses may run ahead of provisions and risk limits — and the gap shows itself by month 9, fifteen months before a fixed-horizon check could confirm it.

--8<-- "snippets/prosper-monitoring-brief.txt"

## 1. Train in calmer years {#1-develop-on-calmer-vintages-and-monitor-the-next-year}

Use 2009–2010 36-month loans for development and the next origination year, 2011, for monitoring. This chronological out-of-time split fits the model on earlier vintages and deploys it on later loans.

```python
import numpy as np
from prosper_common import load_prosper

--8<-- "code/credit/prosper_underpredict.py:under-load"

--8<-- "code/credit/prosper_underpredict.py:under-split"
```

Run the full script: `uv run python docs/code/credit/prosper_underpredict.py`.

--8<-- "snippets/dataset-script-note.txt"

## 2. The model forecasts the next year {#2-fit-the-model-and-predict-the-monitoring-cohort}

Use the same forecasting helper and settings as [Monitor a default CIF](monitor-default-cif.md#2-fit-the-survival-model-and-predict-defaults). Development rows come from 2009–2010; the monitoring cohort is the 2011 vintage. The helper produces one portfolio-level predicted default curve.

```python
import numpy as np
from prosper_common import fit_survival_model, predicted_default_cif

--8<-- "code/credit/prosper_underpredict.py:under-grid"

--8<-- "code/credit/prosper_underpredict.py:under-model"
```

## 3. The forecast falls below the band {#3-compare-the-prediction-with-the-band}

Build the 95% confidence band for the observed default curve on the 2011 loans and test the forecast against it. The band captures ordinary sampling noise across all months together; `gof_test` is two-sided, so it catches a forecast that is too high or too low.

```python
import samesame as ss

--8<-- "code/credit/prosper_underpredict.py:under-band"
```

Expected output:

```text
Development loans: 7655
Monitoring loans: 9651
Predicted inside band: 1/8
Default CIF at 12 months: observed=0.075, predicted=0.052
Default CIF at 24 months: observed=0.164, predicted=0.137
GOF p-value: 0.0010, statistic: 10.40
```

The thermometer reads hot early. The forecast stays inside the band at month 6, then slips below it from month 9 on. At 12 months, 7.5% of loans had defaulted against 5.2% predicted. By 24 months, 16.4% had defaulted against 13.7% predicted, and the gap keeps widening. Only 1 of the 8 grid points sits inside the band — month 6; month 3 is not evaluated because no loan defaulted by month 3. The p-value is 0.0010, the smallest possible with 999 bootstrap replicates, so the gap is not ordinary sampling noise. This is not a model that errs politely. It errs in the expensive direction.

![Observed default CIF with simultaneous band and a predicted default CIF below the band.](../assets/prosper_underpredict.svg)

## What a lender sees at the band exit {#what-underprediction-means-for-monitoring}

**The alert.** The forecast is below the lower band at every evaluated month from 9 to 24.

**What it means.** Observed defaults accumulate faster than the model predicts, and the gap widens by 24 months. This is the adverse direction: defaults and losses may exceed provisions and risk limits.

**What to do next.** Review underwriting and early collections, revisit loss provisions and pricing, and check whether the 2011 cohort's mix or credit conditions changed.

**Why it arrives early.** A 24-month fixed-horizon check needs resolved 24-month outcomes; the band uses the histories available each quarter, so the gap appears by month 9 — fifteen months before the fixed-horizon verdict. The observed curve still accounts for prepayment.

The band describes uncertainty in the observed default curve. `gof_test` holds the forecast fixed and excludes fitting uncertainty, so a band exit identifies a gap to investigate, not its cause. See [CIF.band and goodness-of-fit test](../reference/cif-band.md) for formulas and details.

## Closing the monitoring loop

Three acts, one band. Act one: the stable forecast stayed inside — silence, correctly read. Act two: the forecast left above — caution the portfolio did not need. Act three: the forecast left below — defaults the model did not see coming.

In production, build the observed band once. Reuse it for each updated forecast. Investigate the moment a forecast leaves it, in either direction. That turns one-off validation into a live monitoring loop — and the next plot twist arrives by month 9, not month 24.

## Next steps

- Revisit [Monitor a default CIF](monitor-default-cif.md) for the baseline split and confidence-band check.
- Compare with [Catch overprediction](cif-overprediction.md), where the forecast sits above the band.
- See [`CIF.band`](../reference/cif-band.md) for the band formula and [`API: Testing`](../reference/testing.md) for the result fields.
