# Glossary

These definitions use each term in the same way across the docs. For signatures and result fields, see [API: Testing](testing.md).

| Term | Meaning |
|---|---|
| **AUROC** | Area under the receiver operating characteristic curve. It is the probability that a randomly chosen positive case scores above a randomly chosen negative case, with ties counting as half. In `MannWhitneyU`, `target` is positive and `source` is negative. |
| **AUROC gap** | `AUROC(candidate) - AUROC(reference)`. Asymptotic `DeLong` tests whether this difference is zero; its permutation version uses within-case exchangeability. `alternative` selects a direction. See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md). |
| **candidate / reference** | The two models in a paired comparison. `candidate` is the model being considered; `reference` is the model used as the baseline. Both score the same cases with known outcomes. |
| **shape gap** | A difference between two ROC curves. `Venkatraman` tests for this difference but does not say which model has the higher AUROC. |
| **alternative** | The tail or direction used to assess the statistic: a difference either way (`two-sided`), a larger statistic (`greater`), or a smaller statistic (`less`). The available choices depend on the test; for `DeLong`, they refer to the sign of the AUROC gap. |
| **common support / covariate overlap** | Feature profiles represented in both groups. Overlap weighting gives these profiles more influence; it cannot create overlap where none exists. |
| **harm** | A worse outcome or a change that signals a problem you want to prevent. Define what this means for your application before testing. |
| **harmful direction** | The direction of a measure that signals worse outcomes. `Dsos` expects higher values to mean more harm; reverse the sign if lower values are worse. |
| **out of sample / out of fold** | A prediction for a case the model did not use for training. This helps avoid overly optimistic scores and misleading results. |
| **overlap / ESS** | `.overlap()` uses estimated group probabilities to create weights. `.ess` is Kish's effective sample size, `(sum w)^2 / sum(w^2)`: a summary of weight concentration, not a literal count. Check and report ESS with each weighted result. |
| **p-value** | How unusual the observed statistic, or a more extreme one, would be if the test's null hypothesis were true. The `alternative` defines which results count as more extreme. A p-value is not the probability that the null is true, an effect size, or the probability that harm occurred. |
| **permutation p-value** | A p-value based on a permutation distribution. Two-group tests permute group labels; paired tests swap candidate and reference predictions within each case. |
| **`seed`, `n_permutations`** | For sampled permutation tests, the seed controls the random draw and `n_permutations` sets the number of resamples requested. Record both to reproduce the run. |
| **null hypothesis** | The reference scenario used to calculate the p-value. Two-group permutation tests hold scores and weights fixed and use label exchangeability; paired permutation tests hold outcomes fixed and swap predictions within cases; asymptotic `DeLong` tests equal AUROCs. |
| **`source` / `target`** | `source` is the reference group; `target` is the group under review. Often these are past and current data, but define the groups for your analysis. |
| **holder** | A test object that keeps data and settings together. Create it, configure it, call it, and read `pvalue`. Configuration returns a new holder. |
| **score** | One number for each case, such as predicted risk, confidence, prediction error, or an outcome. Choose a score that matches the question. |
| **shift** | A change in the ordering of values between `source` and `target`. `MannWhitneyU` checks whether the rank probability differs from `0.5`; this does not detect every distributional change, and a shift is not automatically harm. |
| **`TestResult`** | The fixed result returned by a test call. It holds `pvalue`, `statistic`, `test_name`, `alternative`, and `extra`. |

--8<-- "snippets/abbreviations.txt"
