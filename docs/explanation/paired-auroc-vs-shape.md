# Paired AUROC versus shape

Two models can rank cases equally well overall but make different trade-offs at the cutoffs you use. Choose the comparison that matches your decision.

## 1. What each test compares

`DeLong` compares the models' area under the receiver operating characteristic curve (AUROC). An AUROC is the probability that a score ranks a case that has the outcome above one that does not, so it summarizes overall ranking.

`Venkatraman` compares the models' receiver operating characteristic (ROC) curves: the trade-offs they make across score cutoffs.

| | `DeLong` | `Venkatraman` |
|---|---|---|
| Question | Does one model rank cases better overall? | Do the models make different trade-offs across cutoffs? |
| Null | The two AUROC values are equal | The two curves are identical at every operating point (perfectly superposed) |
| `statistic` | `AUROC(candidate) - AUROC(reference)` | Non-negative summed gap between the curves |
| Direction | Choose `greater`, `less`, or `two-sided` | Always `greater` |
| Use when | The overall ranking matters to your decision | Different error trade-offs matter to your decision |
| What it may miss | Curves that cross but have the same AUROC | Which model has the higher AUROC |

![Crossing ROC curves with the same AUROC but different shapes.](../assets/crossing-rocs.svg)

The candidate does better at some cutoffs, while the reference does better at others. Their overall AUROCs can still be similar.

## 2. How the paired comparison works

For the permutation versions, outcomes stay fixed while the two predictions are swapped within each case. The null assumes that candidate and reference predictions are exchangeable within each case.

For `DeLong`, the two AUROCs are correlated because they are computed on the same cases, so the asymptotic test includes a covariance term. Some DeLong documentation calls the quantity AUC; `samesame` calls it AUROC. Two separate confidence intervals can overlap even when the difference is clearly on one side of zero; do not use that overlap as a test.

pROC reports `Z` and a confidence interval for the paired DeLong difference. Stata `roccomp` reports a chi-square statistic. This package reports the difference itself, so compare the sign and size, not the field name.

For `Venkatraman`, the statistic is a non-negative curve gap, so larger gaps are more extreme. The test does not identify which model has the better curve. pROC documents `roc.test` as "Compare two ROC curves" and sets its AUC estimate to `NULL` for this method because an AUC is not relevant. This package labels the direction `greater` because the gap cannot be negative.

Rejection says the curves differ somewhere, not which model is better. Do not use it to order models by AUROC; see [`Venkatraman`](../reference/venkatraman.md#what-this-does-not-establish) for the type III error caution.

`DeLong` offers explicit `.asymptotic()` and `.permutation()` methods; `Venkatraman` uses permutations. See [API: Testing](../reference/testing.md) for exact inputs and results.

## Next steps

- Run both comparisons in [Compare models](../tutorials/compare-scorers.md).
- See [`DeLong`](../reference/delong.md) and [`Venkatraman`](../reference/venkatraman.md) for the paired-ROC vocabulary.

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.
