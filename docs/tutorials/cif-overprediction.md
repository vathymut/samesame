# Tutorial: Catch overprediction

Act one ended in silence: all seven evaluated quarterly points stayed inside the band on a stable holdout in [Monitor a default CIF](monitor-default-cif.md). You trust the band now. Act two tests that trust.

Act two changes the weather. A model developed on 2007 originations learned in a high-default climate. Credit conditions then improve. The model meets 2009–2010 originations — and it still forecasts the old storm. It carries the stress-era relationship between features and default into a calmer portfolio, so it predicts defaults that never arrive.

This is the **overprediction alert**: the deployed forecast leaves the 95% band above the observed curve. The model cries "default" too loudly. The cost lands in provisions, pricing, and capital held against losses that do not come.

--8<-- "snippets/prosper-monitoring-brief.txt"

## 1. Train in the stress years {#1-use-a-stress-vintage-for-development}

Develop the model on 2007 36-month loans and monitor all 2009–2010 36-month loans. Draw a seeded 9,000-loan sample from the 11,460 eligible 2007 loans so the tutorial stays fast and reproducible. This is an out-of-time split: a high-default vintage meets a calmer portfolio.

```python
import numpy as np
from prosper_common import load_prosper

--8<-- "code/credit/prosper_overpredict.py:over-load"

--8<-- "code/credit/prosper_overpredict.py:over-split"
```

Run the full script: `uv run python docs/code/credit/prosper_overpredict.py`.

--8<-- "snippets/dataset-script-note.txt"

## 2. The model forecasts the calmer book {#2-fit-the-model-and-predict-the-monitoring-cohort}

Use the same forecasting helper and settings as [Monitor a default CIF](monitor-default-cif.md#2-fit-the-survival-model-and-predict-defaults). Development rows come from 2007; the monitoring cohort is all 2009–2010 loans, not the baseline's 25% holdout. The helper produces one portfolio-level predicted default curve.

```python
import numpy as np
from prosper_common import fit_survival_model, predicted_default_cif

--8<-- "code/credit/prosper_overpredict.py:over-grid"

--8<-- "code/credit/prosper_overpredict.py:over-model"
```

## 3. The forecast leaves the band {#3-compare-the-prediction-with-the-band}

Build the 95% confidence band for the observed default curve on the 2009–2010 cohort and test the forecast against it. The band captures ordinary sampling noise across all months together; `gof_test` is two-sided, so it catches a forecast that is too high or too low.

```python
import samesame as ss

--8<-- "code/credit/prosper_overpredict.py:over-band"
```

Expected output:

```text
Development loans: 9000
Monitoring loans: 7655
Predicted inside band: 0/8
Default CIF at 12 months: observed=0.047, predicted=0.145
Default CIF at 24 months: observed=0.110, predicted=0.295
GOF p-value: 0.0010, statistic: 31.92
```

The gap is not subtle. At 12 months, 4.7% of loans had defaulted against 14.5% predicted — three times the observed rate. At 24 months, 11.0% had defaulted against 29.5% predicted. Zero of the seven evaluated quarterly points stay inside the band; month 3 is not evaluated because no loan defaulted by month 3. The p-value is 0.0010, the smallest possible with 999 bootstrap replicates, so the gap is not ordinary sampling noise. The old storm is in the model, not in the book.

![Observed default CIF with simultaneous band and a predicted default CIF above the band.](../assets/prosper_overpredict.svg)

## What a lender sees at the band exit {#what-overprediction-means-for-monitoring}

**The alert.** The forecast is above the upper band at every evaluated month from 6 to 24.

**What it means.** The model predicts a higher default rate than the cohort experienced: the portfolio is safer than the model expects, or the model is stale and too conservative for later vintages.

**What to do next.** Review whether provisions, pricing, or capital are too conservative for the realized curve. Check underwriting, portfolio mix, or genuine credit-quality improvement before recalibrating.

**Why it arrives early.** The gap is already visible at month 6, the first evaluated grid point: the forecast sits above the upper band there and never comes back. A 24-month fixed-horizon check needs 24-month outcomes; the observed band turns the default path into an early warning.

The band describes uncertainty in the observed default curve. `gof_test` holds the forecast fixed and excludes fitting uncertainty, so a band exit identifies a gap to investigate, not its cause. See [CIF.band and goodness-of-fit test](../reference/cif-band.md) for formulas and details.

## Next: the opposite warning {#next-steps}

The forecast left the band above: the model was too cautious about defaults. The risk lenders worry about most is the mirror image:

- [Catch underprediction](cif-underprediction.md) shows defaults running hotter than forecast and the curve falling below the band.
- Return to [Monitor a default CIF](monitor-default-cif.md) for the baseline split and confidence-band check.
