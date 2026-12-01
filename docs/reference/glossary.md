# Glossary

These definitions use each term in the same way across the docs. For signatures and result fields, see [API: Testing](testing.md).

| Term | Meaning |
|---|---|
| **AUROC** | A summary of how often values from one group rank above values from another. `MannWhitneyU` reports AUROC. `Dsos` reports a different measure that focuses on the high-value tail. |
| **AUROC gap** | `AUROC(candidate) - AUROC(reference)`. `DeLong` tests whether this difference is larger than expected. See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md). |
| **candidate / reference** | The two models in a paired comparison. `candidate` is the model being considered; `reference` is the model used as the baseline. Both score the same cases with known outcomes. |
| **shape gap** | A difference between two ROC curves. `Venkatraman` tests for this difference but does not say which model has the higher AUROC. |
| **alternative** | The direction a test checks: a difference either way (`two-sided`), a higher value (`greater`), or a lower value (`less`). The available choices depend on the test. |
| **common support** | The range of feature profiles found in both groups. Overlap weighting gives these profiles more influence. It cannot create overlap where none exists. |
| **harm** | A worse outcome or a change that signals a problem you want to prevent. Define what this means for your application before testing. |
| **harmful direction** | The direction of a measure that signals worse outcomes. `Dsos` expects higher values to mean more harm; reverse the sign if lower values are worse. |
| **out of sample / out of fold** | A prediction for a case the model did not use for training. This helps avoid overly optimistic scores and misleading results. |
| **overlap / ESS** | `.overlap()` uses estimated group probabilities to create weights. `.ess` estimates how much information remains after weighting. Check and report ESS with each weighted result. |
| **p-value** | A measure of how consistent a result is with the no-effect scenario a test checks. Smaller values mean the result is less consistent with that scenario. A small p-value is not the probability that harm occurred or that the no-effect scenario is true. |
| **permutation p-value** | A p-value calculated by comparing the result with results from repeatedly rearranging group labels or paired model predictions. |
| **`seed`, `n_permutations`** | The setting that controls the random rearrangements and the number of rearrangements. Set and report them to make a run repeatable. |
| **null** | The no-effect scenario a test compares the data with. Its exact meaning depends on the test. |
| **`source` / `target`** | `source` is the reference group; `target` is the group under review. |
| **holder** | A test object that keeps data and settings together. Create it, configure it, call it, and read `pvalue`. Configuration returns a new holder. |
| **score** | One number for each case, such as predicted risk, confidence, prediction error, or an outcome. Choose a score that matches the question. |
| **shift** | A change in the ordering of values between `source` and `target`. `MannWhitneyU` checks for this kind of change. A shift is not automatically harm. |
| **`TestResult`** | The fixed result returned by a test call. It holds `pvalue`, `statistic`, `test_name`, `alternative`, and `extra`. |

--8<-- "snippets/abbreviations.txt"
