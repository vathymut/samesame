# Paired AUROC versus shape

**Purpose:** explain why comparing overall ranking and comparing full trade-offs are different questions.
**Read this when:** you are comparing two models on the same cases with known outcomes.
**Prerequisites:** both models must score the same cases, and the outcomes must be known. [Compare models](../tutorials/compare-scorers.md) walks through the setup.

Two models can rank cases equally well overall but behave differently at the cutoffs where you use them. For example, one model may catch more positive cases only when it also flags more negative cases. Choose the comparison based on what you would act on: overall ranking or the models' trade-offs across cutoffs.

## 1. What each test compares

`DeLong` compares the models' AUROC values. AUROC is the probability that a randomly chosen case with the outcome receives a higher score than a case without it, with ties counting as half.

`Venkatraman` compares the paired empirical ROC curves. Each operating point shows the trade-off between sensitivity (the true positive rate) and the false positive rate as the score cutoff changes.

| | `DeLong` | `Venkatraman` |
|---|---|---|
| Question | Does one model rank cases better overall? | Do the models make different trade-offs across cutoffs? |
| `statistic` | `AUROC(candidate) - AUROC(reference)` | Non-negative summed gap between the curves |
| Direction | Choose `greater`, `less`, or `two-sided` | Always `two-sided` |
| Use when | The overall ranking matters to your decision | Different error trade-offs matter to your decision |
| What it may miss | Curves that cross but have the same AUROC | Which model has the higher AUROC |

The models can have the same AUROC and different curves. Do not read a small `Venkatraman` p-value as evidence that one model has a higher AUROC. Use `DeLong` to compare overall ranking and `Venkatraman` to compare trade-offs.

![Two crossing ROC curves with tied AUROC but different shapes.](../assets/crossing-rocs.svg)

The candidate does better at some cutoffs, while the reference does better at others. Their overall AUROCs can still be similar.

## 2. How the paired comparison works

Both tests keep the known outcomes fixed. For the permutation version, they also keep each observation's pair of predictions together, then swap which prediction belongs to which model. This uses a within-case exchangeability null: under the null, the candidate and reference labels are interchangeable within each pair. The permutation p-value measures how extreme the observed statistic is under those swaps.

1. Keep the outcomes fixed.
2. Keep each case's pair of predictions together.
3. Swap the model labels within each pair.
4. Compare the observed result with the results from these swaps.

`DeLong` uses an asymptotic normal test with a paired covariance estimate by default. `Venkatraman` uses permutations by default. See [API: Testing](../reference/testing.md) for result fields and [Report a result](../how-to/report-a-result.md) for the settings to record.

Choose the comparison that matches the decision: overall ranking or trade-offs at different cutoffs.

## Next steps

1. Follow [Compare models](../tutorials/compare-scorers.md) to run both comparisons.
2. See [Monitor model scores](../tutorials/monitor-credit.md) for a different kind of model check.
3. See [API: Testing](../reference/testing.md) for exact inputs and outputs.

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.

--8<-- "snippets/abbreviations.txt"
