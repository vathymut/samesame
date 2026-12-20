# Paired AUROC versus shape

The headline numbers tie. The models still disagree — at the exact cutoff your policy uses. A tie overall can hide a fight at the operating point.

Two models can rank cases equally well overall but make different trade-offs at the cutoffs you use. Choose the comparison that matches your decision.

## 1. What each test compares

Meet the two judges. `auroc_difference` (DeLong's test) compares the models' area under the receiver operating characteristic curve (AUROC). An AUROC is the probability that a score ranks a case with `labels = 1` above one with `labels = 0`, so it summarizes overall ranking. Judge one keeps one scoreboard.

`roc_curve_difference` (the Venkatraman-Begg test) compares the models' receiver operating characteristic (ROC) curves: the trade-offs they make across score cutoffs. Judge two replays every cutoff and asks whether the curves ever part ways.

| | `auroc_difference` | `roc_curve_difference` |
|---|---|---|
| Question | Does one model rank cases better overall? | Do the models make different trade-offs across cutoffs? |
| Null | The two AUROC values are equal | The two curves are identical at every operating point (perfectly superposed) |
| `statistic` | `AUROC(candidate) - AUROC(reference)` | Non-negative summed gap between the curves |
| Direction | Choose `greater`, `less`, or `two-sided` | Always `greater` |
| Use when | The overall ranking matters to your decision | Different error trade-offs matter to your decision |
| What it may miss | Curves that cross but have equal AUROC values | Which model has the higher AUROC |

![Crossing ROC curves with equal AUROC values but different shapes.](../assets/crossing-rocs.svg)

Stare at the crossing curves. The candidate can do better at some cutoffs and the reference at others, even when overall AUROC is similar. The tie is real. So is the disagreement.

## 2. How the paired comparison works

Both judges share one ritual. For the permutation versions, outcomes stay fixed while the two predictions are swapped within each case. The null assumes candidate and reference predictions are exchangeable within each case.

For `auroc_difference`, both AUROCs come from the same cases, so the asymptotic test includes their covariance. Two separate intervals for the AUROCs can overlap even when the difference is clearly on one side of zero. Some DeLong documentation calls the quantity AUC; `samesame` calls it AUROC.

pROC reports `Z` and a confidence interval for the paired DeLong difference. Stata `roccomp` reports a chi-square statistic. This package reports the difference itself, so compare the sign and size, not the field name.

For `roc_curve_difference`, the statistic is a non-negative curve gap, so larger gaps are more extreme. This package labels the direction `greater` because the gap cannot be negative.

A rejection says the curves differ somewhere. To compare overall ranking, use `auroc_difference`; see [`roc_curve_difference`](../reference/venkatraman.md) for the curve-gap statistic and examples.

`auroc_difference` defaults to `method="asymptotic"` and also offers `method="permutation"`; `roc_curve_difference` uses permutations. See [API: Testing](../reference/testing.md) for exact inputs and results.

## Next steps

- Run both comparisons in [Compare models](../tutorials/compare-scorers.md).
- See [`auroc_difference`](../reference/delong.md) and [`roc_curve_difference`](../reference/venkatraman.md) for the paired-ROC vocabulary.

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.
