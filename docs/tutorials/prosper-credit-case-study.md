# Tutorial: Prosper credit case study

A new loan cohort arrives and scores move. A challenger model beats the
incumbent. Neither result answers the lender's question: is the default
forecast still right for the loans on the book?

This case study follows the score shift and the default forecast on one
portfolio of 36-month Prosper loans. The two checks answer different questions.

The analysis uses 5,741 loans from 2009–2010 to fit a calm model and 1,914
holdout loans. A 9,651-loan cohort from 2011 is the candidate; a 9,000-loan
sample from 2007 fits a stress-era model.

## 1. Did the scores move toward harm? {#score-shift}

The calm model scores the 2009–2010 holdout and the 2011 cohort out of sample.
The risk score is the predicted default probability by month 24.

??? example "Peek under the hood"

    ```python
    --8<-- "code/tutorials/prosper_case_study.py:score-shift"
    ```

| Check | p-value | Read |
|---|---:|---|
| `rank_shift` (any rank difference) | 0.0002 | Candidate scores differ from reference. |
| `adverse_shift` (harmful high-risk tail) | 0.3232 | No evidence of harm. |

!!! success "Verdict"
    A score shift, not a harm signal.

The first test counts a change in either direction; the second looks only at
the harmful high-risk tail. A p-value above 0.05 is not proof of safety: these
data do not show enough evidence of an adverse shift. See
[Nulls and p-values](../concepts/nulls-and-p-values.md) and
[Compare score groups](../guides/compare-score-groups.md).

## 2. Did the better model forecast the book? {#forecast-band}

The challenger beats the incumbent on the 1,914-loan holdout: AUROC rises from
0.59 to 0.64 (p = 0.0025), and the ROC curves differ (p = 0.0001). That settles
ranking, not the level of defaults.

![Three CIF monitoring checks: within band, overprediction, and underprediction](../assets/prosper_cif_monitoring.svg)

<p class="ss-caption"><em>Left: the forecast behaves. Middle: it runs hot. Right: it runs cold.</em></p>

Build an observed default CIF band on quarterly months 3 to 24. Month 3 is
omitted because the observed estimate is 0, so each check evaluates 7 of 8
points; the warning is expected.

| Scenario | Fit → monitor | p-value | Inside band | At 24 months observed / predicted | Read |
|---|---|---:|---:|---|---|
| Holdout | 2009–2010 development → holdout | 0.2710 | 7/7 | 0.109 / 0.120 | <span class="ss-chip ss-chip--match">Matches</span> |
| Overprediction | 2007 stress → 2009–2010 | 0.0010 | 0/7 | 0.110 / 0.295 | <span class="ss-chip ss-chip--high">Too high</span> |
| Underprediction | 2009–2010 development → 2011 | 0.0010 | 1/7 | 0.164 / 0.129 | <span class="ss-chip ss-chip--low">Too low</span> |

??? example "Peek under the hood"

    ```python
    --8<-- "code/tutorials/prosper_case_study.py:forecast-band"
    ```

!!! warning "Verdict"
    The forecast matched its holdout, then missed in both directions when the
    book changed.

On the holdout, every evaluated point sits inside the band. The stress-era
model is far too high for the calmer 2009–2010 book, and the calm model is too
low for 2011. The figure shows the direction; the table gives the size.

The band covers the observed CIF, not a prediction interval, and treats the
forecast as fixed. It tests a marginal curve, not individual calibration;
define repeated-monitoring rules in advance. See [Monitor a CIF](../guides/monitor-cif.md),
[CIF bands](../concepts/cif-bands.md), and the [`CIF`](../reference/api.md#samesame.CIF)
API entry.

## Deploy the better model, then watch the band

The challenger wins on ranking. That is the model to deploy. The band does not
argue for keeping the incumbent. It shows what the ranking test cannot: where
the better model's predicted default curve stops matching the book.

On the calm holdout, the forecast matches. In 2011, the challenger predicts a
12.9% default CIF at month 24; 16.4% is observed. The adverse-shift test on
that cohort had shown no harm signal.

Use the band as a monitoring control. Run it by cohort and by key segment, such
as credit-score band or loan size. Predefine the alert policy, and investigate
or recalibrate where the forecast leaves the band.

!!! quote "Deploy the better model"
    Do not treat ranking as calibration. Monitor the default curve by cohort
    and segment.

## Run it yourself

Run `uv run --group tutorial python docs/code/tutorials/prosper_case_study.py`.
The [script](https://github.com/vathymut/samesame/blob/main/docs/code/tutorials/prosper_case_study.py)
downloads the [Prosper data](https://doi.org/10.17632/6r6c3fhxtd.4) and fixes
the splits, seeds, and settings.
