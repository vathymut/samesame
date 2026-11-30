# Glossary

One term, one meaning, everywhere. For signatures and result fields, see [API Testing](testing.md).

| Term | Meaning |
|---|---|
| **AUROC** | Area Under the Receiver Operating Characteristic curve (AUROC). `MannWhitneyU` reports target-over-source AUROC. `Dsos` reports a tail-weighted AUC. The two statistics differ. |
| **AUROC gap** | The difference `AUROC(candidate) - AUROC(reference)`. `DeLong` tests this gap. Read [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) for context. |
| **candidate / reference** | The two models in a paired test. `candidate` is the new model and `reference` is the baseline. Both share labels. |
| **shape gap** | Any difference between two ROC curves. `Venkatraman` tests this gap. It does not name the better model. |
| **alternative** | The tested direction. `MannWhitneyU` uses `two-sided`. `Dsos` uses `greater`. `DeLong` accepts `two-sided`, `greater`, or `less`. `Venkatraman` uses `two-sided`. |
| **common support** | The feature region with observations from `source` and `target`. Overlap weighting favours this region. Weighting does not create missing overlap. |
| **harm** | Movement of `target` into the high-score tail. Define the harmful direction before testing. |
| **harmful direction** | The score direction that marks worse outcomes. `Dsos` tests toward higher scores. Negate the scores when lower values mark worse outcomes. |
| **out of sample / out of fold** | A value from a model that did not train on that observation. The rule covers scores and domain probabilities to protect the p-value. |
| **overlap / ESS** | `.overlap()` builds overlap weights from calibrated `P(target\|x)` values. `.ess` reports Kish effective sample size for `source` and `target`. Check `.ess` with each weighted p-value. |
| **permutation p-value** | A p-value from a randomized null. Sample tests shuffle labels with scores fixed. Paired tests swap candidate and reference within each observation. |
| **`seed`, `n_permutations`** | The random state and the resample count for a permutation test. Fix both for reproducibility. Report both with the result. |
| **`source` / `target`** | The reference sample and the sample under review. Think training data versus current deployment. |
| **holder** | A test object that holds data. Make holder, configure holder, call holder, read `pvalue`. Configuration returns a new holder. |
| **score** | One number per observation. Examples include risk, confidence, error, and outcome. Each score answers a separate question. |
| **shift** | A rank-based score difference between `source` and `target`. `MannWhitneyU` detects shift. A shift is not automatically harm. |
| **`TestResult`** | The frozen result from each test call. It holds `pvalue`, `statistic`, `test_name`, `alternative`, and `extra`. |

--8<-- "snippets/abbreviations.txt"
