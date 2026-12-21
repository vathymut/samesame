# Compare models

Use paired tests when both models score the same cases and you know each case's
binary outcome. Put the outcomes in `labels`, the model under review in
`candidate`, and the baseline in `reference`. Keep the three arrays aligned by
case.

| Test | Question | Statistic |
|---|---|---|
| `auroc_difference` | Do the models rank cases differently overall? | `AUROC(candidate) - AUROC(reference)` |
| `roc_curve_difference` | Do the models make different trade-offs across operating points? | Sum of absolute gaps in total errors across rank thresholds |

`auroc_difference` is DeLong's test. Its default `method="asymptotic"` ignores
`seed`, `n_permutations`, and `batch`. Use `method="permutation"` for small
samples or AUROCs near 0 or 1. Pick `alternative` before you see the result.

`roc_curve_difference` is the Venkatraman-Begg test. The null is that the two
ROC curves are identical at every operating point. The statistic is a sum over
rank thresholds, not an integral. The test is one-sided by design and always
reports `"greater"`.

![Two ROC curves cross while their AUROC values are equal](../assets/crossing-rocs.svg){ width="420" }

Equal AUROC values do not imply identical curves. Both tests account for the
pairing because they use the same cases. A test for independent groups does not
fit this design.

Run both tests on the Prosper holdout in [tutorial Act 3](../tutorials/prosper-credit-case-study.md#act-3).
For exact inputs and options, see the [`auroc_difference`](../reference/api.md#samesame.auroc_difference)
and [`roc_curve_difference`](../reference/api.md#samesame.roc_curve_difference)
API entries.
