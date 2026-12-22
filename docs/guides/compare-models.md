# Compare models

Use paired tests when both models score the same cases and you know each case's
binary outcome. Put the outcomes in `labels`, the model under review in
`candidate`, and the baseline in `reference`. Keep the arrays aligned by case.

| Test | Question |
|---|---|
| `auroc_difference` | Do the models rank cases differently overall? |
| `roc_curve_difference` | Do the models make different trade-offs across operating points? |

`auroc_difference` reports the difference in AUROC. Its default asymptotic
method uses DeLong's normal approximation; use it for routine comparisons.
Consider `method="permutation"` for small samples or AUROCs near 0 or 1.

`roc_curve_difference` is the Venkatraman-Begg test. It asks whether the two
ROC curves are identical at every operating point. It is one-sided and always
reports `"greater"`.

Equal AUROC values do not imply identical curves. Both tests account for the
pairing because they use the same cases. A test for independent groups does not
fit this design.

Run the [Prosper model-comparison tutorial](../tutorials/prosper-model-comparison.md)
for a worked example. See the
[`auroc_difference`](../reference/api.md#samesame.auroc_difference) and
[`roc_curve_difference`](../reference/api.md#samesame.roc_curve_difference) API
entries for exact options.
