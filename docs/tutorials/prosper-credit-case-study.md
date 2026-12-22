# Tutorial: Monitor a deployed risk model

A model is fit on 2009–2010 loans and used to score a 2011 cohort. The scores
shift. Is the model's default forecast still right for the loans on the book?

This case study monitors one portfolio of 36-month Prosper loans. It checks the
scores first, then the predicted default curve. The snippets use `np` for NumPy
and `ss` for `samesame`; the script at the end prepares the inputs.

The analysis uses 5,741 loans from 2009–2010 to fit a calm model and 1,914
holdout loans. A 9,651-loan cohort from 2011 is the candidate; a 9,000-loan
sample from 2007 fits a stress-era model. By month 24, about 11% of the
2009–2010 loans defaulted, compared with 16.4% in 2011 and 28.1% in the 2007
stress sample.

## 1. Did the scores move toward harm? {#score-shift}

The calm model scores the 2009–2010 holdout and the 2011 cohort out of sample.
`reference_risk` and `candidate_risk` hold the predicted default probability by
month 24.

```python
rank = ss.rank_shift(
    candidate_risk,
    reference_risk,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
harm = ss.adverse_shift(
    candidate_risk,
    reference_risk,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
```

```text
rank_shift: p-value=0.0002
adverse_shift: p-value=0.3232
```

`rank_shift` detects a change in either direction. `adverse_shift` looks only at
the harmful high-risk tail and shows no evidence of a shift there.

!!! success "Verdict"
    No harm signal. Not a clean bill of health.

## 2. Did the forecast still match the book? {#forecast-band}

The holdout is the baseline: the calm model is scored on the era it was fit for.
The other checks move the model away from that era. A stress-era model faces a
calmer book, and the calm model faces 2011, which sits between the calm and
stress eras.

`GRID` is quarterly from month 3 to month 24. `predict_default_cif` returns the
model's marginal predicted curve; `report_scenario` prints the p-value and band
coverage.

```python
scenarios = [
    ("Holdout", model_calm, calm_holdout),  # baseline
    ("Overprediction", model_stress, calm_all),  # 2007 model, calmer book
    ("Underprediction", model_calm, candidate),  # 2011 book
]
results = []
for name, model, rows in scenarios:
    band = ss.CIF(data["duration"][rows], data["cause"][rows]).band(
        grid=GRID,
        cause=1,
        seed=12345,
        n_bootstrap=999,
    )
    predicted = predict_default_cif(model, data, rows, GRID)
    result = band.gof_test(predicted)
    report_scenario(name, band, predicted, result)
    results.append((name, band, predicted, result))
```

The loop collects results for the figure. Month 3 is omitted because the observed
estimate is 0, so 7 of 8 grid points are evaluated.

| Scenario | Fit → monitor | p-value | Inside band | At 24 months observed / predicted | Read |
|---|---|---:|---:|---|---|
| Holdout | 2009–2010 development → holdout | 0.2710 | 7/7 | 0.109 / 0.120 | Forecast matches |
| Overprediction | 2007 stress → 2009–2010 | 0.0010 | 0/7 | 0.110 / 0.295 | Forecast too high |
| Underprediction | 2009–2010 development → 2011 | 0.0010 | 1/7 | 0.164 / 0.129 | Forecast too low |

![Three CIF monitoring checks: holdout, overprediction, and underprediction](../assets/prosper_cif_monitoring.svg)

<p><em>Left: the forecast behaves. Middle: it runs hot. Right: it runs cold.</em></p>

!!! warning "Verdict"
    The forecast fit its holdout, then missed the changed book in both directions.

The figure shows the direction; the table gives the size. The 2011 cohort is the
key case: the adverse-shift test found no harm signal, yet its observed 24-month
default rate was 16.4% against a 12.9% forecast. The score check looked at the
harmful tail of scores; it did not compare the forecast with outcomes.

## What to remember

**No adverse shift is not proof of safety. The forecast still has to match the
book.**

Use the band as a monitoring control by cohort and segment, such as credit-score
band or loan size. Predefine the alert policy, and investigate or recalibrate
when the forecast leaves the band.

See [Choose a test](../guides/choose-a-test.md#nulls-and-directions),
[Compare score groups](../guides/compare-score-groups.md), and
[Monitor a CIF](../guides/monitor-cif.md) for the detailed rules. To choose
between candidate models before deployment, see the
[model-comparison tutorial](prosper-model-comparison.md).

## Run it yourself

Run `uv run --group tutorial python docs/code/tutorials/prosper_monitoring.py`.
The [script](https://github.com/vathymut/samesame/blob/main/docs/code/tutorials/prosper_monitoring.py)
downloads the [Prosper data](https://doi.org/10.17632/6r6c3fhxtd.4) and fixes
the splits, seeds, and settings.
