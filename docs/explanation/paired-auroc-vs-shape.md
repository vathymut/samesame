# Paired AUROC versus shape

Two models can rank cases equally well overall but make different trade-offs at the cutoffs you use. Choose the comparison that matches your decision.

## 1. What each test compares

`DeLong` compares the models' area under the receiver operating characteristic curve (AUROC), which summarizes how well each score ranks cases with and without the outcome.

`Venkatraman` compares the models' receiver operating characteristic (ROC) curves: the trade-offs they make across score cutoffs.

| | `DeLong` | `Venkatraman` |
|---|---|---|
| Question | Does one model rank cases better overall? | Do the models make different trade-offs across cutoffs? |
| Null | The two AUROC values are equal | The two curves are identical at every operating point |
| `statistic` | `AUROC(candidate) - AUROC(reference)` | Non-negative summed gap between the curves |
| Direction | Choose `greater`, `less`, or `two-sided` | Always `greater` |
| Use when | The overall ranking matters to your decision | Different error trade-offs matter to your decision |
| What it may miss | Curves that cross but have the same AUROC | Which model has the higher AUROC |

![Crossing ROC curves with the same AUROC but different shapes.](../assets/crossing-rocs.svg)

The candidate does better at some cutoffs, while the reference does better at others. Their overall AUROCs can still be similar.

## 2. How the paired comparison works

For the permutation versions, outcomes stay fixed while the two predictions are swapped within each case. The null assumes that candidate and reference predictions are exchangeable within each case.

For `DeLong`, the two AUROCs are correlated because they are computed on the same cases, so the asymptotic test includes a covariance term. Some DeLong documentation calls the quantity AUC; `samesame` calls it AUROC. Two separate confidence intervals can overlap even when the difference is clearly on one side of zero; do not use that overlap as a test.

For `Venkatraman`, the statistic is a non-negative curve gap, so larger gaps are more extreme. The test does not identify which model has the better curve. [pROC](https://rdrr.io/cran/pROC/man/roc.test.html) now calls it "Compare two ROC curves" and returns no AUC estimate, after readers misread it as an AUC test.

`DeLong` offers explicit `.asymptotic()` and `.permutation()` methods; `Venkatraman` uses permutations. See [API: Testing](../reference/testing.md) for exact inputs and results.

## Next steps

- Run both comparisons in [Compare models](../tutorials/compare-scorers.md).
- Use [Terminology](../reference/terminology.md) for the paired-ROC vocabulary.

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.
