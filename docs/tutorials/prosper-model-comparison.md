# Tutorial: Compare two credit models on the same cases

Same 1,914 holdout loans. Same 208 defaults by month 24. Two models. The
challenger adds loan amount, rate, and debt-to-income to the incumbent's
`cscore`. Does it rank cases better? Does it make different trade-offs across
thresholds?

Both models are fit on the 2009–2010 development sample and scored out of sample
on the holdout. `labels` is 1 for default by month 24 and 0 for a known
non-default. The snippets use `np` for NumPy and `ss` for `samesame`.

## Compare ranking and curve shape

`incumbent_risk` and `challenger_risk` hold each model's score for the same
cases. `auroc_difference` compares overall ranking. `roc_curve_difference`
compares the full curves.

```python
ranking = ss.auroc_difference(
    labels,
    challenger_risk,
    incumbent_risk,
)
curves = ss.roc_curve_difference(
    labels,
    challenger_risk,
    incumbent_risk,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
```

| Check | Result | Read |
|---|---|---|
| AUROC, incumbent → challenger | 0.59 → 0.64 | The challenger ranks cases better overall. |
| `auroc_difference` | p = 0.0025 | Evidence that the AUROC values differ. |
| `roc_curve_difference` | p = 0.0001 | Evidence that the ROC curves differ. |

Both tests account for pairing because they use the same cases. Equal AUROC
values would not imply identical curves.

!!! success "Verdict"
    Better ranking. Different curve. Deploy the challenger.

## Choose on ranking. Monitor on calibration.

A better AUROC is a reason to deploy, not proof of calibration. After
deployment, use the [monitoring tutorial](prosper-credit-case-study.md) and
[Monitor a CIF](../guides/monitor-cif.md) to check the forecast by cohort and
segment.

## Run it yourself

Run `uv run --group tutorial python docs/code/tutorials/prosper_model_comparison.py`.
The [script](https://github.com/vathymut/samesame/blob/main/docs/code/tutorials/prosper_model_comparison.py)
downloads the [Prosper data](https://doi.org/10.17632/6r6c3fhxtd.4) and fixes
the splits, seeds, and settings.
