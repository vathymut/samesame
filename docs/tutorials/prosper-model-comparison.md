# Tutorial: Compare two credit models on the same cases

Two models score the same loans, and some loans default by month 24. Which model
ranks the loans better? Does it make different trade-offs across operating
points?

This case study compares an incumbent model with a challenger on Prosper
36-month loans. Both are fit on the 2009–2010 development sample and scored out
of sample on the 1,914-loan holdout.

The incumbent scores with `cscore`. The challenger adds loan amount, rate, and
debt-to-income. The paired sample keeps holdout loans with known 24-month
status: 1,914 loans, including 208 defaults. `labels` is 1 for default by month
24 and 0 for a known non-default.

The snippets use `np` for NumPy and `ss` for `samesame`.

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

## Deploy, then monitor

The challenger is the better model to deploy. Ranking does not show whether its
predicted default curve matches the book. After deployment, use the
[monitoring tutorial](prosper-credit-case-study.md) and
[Monitor a CIF](../guides/monitor-cif.md) to check the forecast by cohort and
segment.

## Run it yourself

Run `uv run --group tutorial python docs/code/tutorials/prosper_model_comparison.py`.
The [script](https://github.com/vathymut/samesame/blob/main/docs/code/tutorials/prosper_model_comparison.py)
downloads the [Prosper data](https://doi.org/10.17632/6r6c3fhxtd.4) and fixes
the splits, seeds, and settings.
