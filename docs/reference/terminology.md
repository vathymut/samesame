# Terminology

Use the same terms for samples, scores, and results on every page. Each test page gives the full set of names and implementations that other software uses.

## Core terms

| Term | Meaning | Avoid |
|---|---|---|
| `candidate` | The sample or model under review. | target, source |
| `reference` | The baseline sample, model, or distribution. | source, control |
| Score | A numeric value for one observation. A score is not an outcome. | using score for the outcome |
| Adverse shift | A move toward worse outcomes in the candidate sample. | distribution shift when the question is harm |

All two-sample constructors take `candidate` first and `reference` second. The paired tests use the same pair. `labels` holds the known outcome for each case.

## Names for the same test

| Test | Also called | Statistic |
|---|---|---|
| `MannWhitneyU` | Mann–Whitney U, Wilcoxon rank-sum, Mann–Whitney–Wilcoxon (MWW), Wilcoxon–Mann–Whitney (WMW) | AUROC, the U statistic scaled by the group sizes |
| `Dsos` | D-SOS, test for no adverse shift | Tail-weighted AUC, related to WAUC |
| `DeLong` | DeLong's test, DeLong–DeLong–Clarke-Pearson, paired AUC comparison | `AUROC(candidate) - AUROC(reference)` |
| `Venkatraman` | Venkatraman–Begg, Venkatraman's test for two paired ROC curves | Summed absolute gap between ROC curves |

## Calls and result fields

| Test | `samesame` | Other calls | Their statistic |
|---|---|---|---|
| Mann–Whitney U | `MannWhitneyU(candidate, reference)` | SciPy `mannwhitneyu(x, y)`; R `stats::wilcox.test(x, y)`; Stata `ranksum`; Julia `MannWhitneyUTest(x, y)` | `U` (SciPy, Julia), `W` (R), `T` (Stata) |
| D-SOS | `Dsos(candidate, reference)` | R `dsos::pt_from_os`, `dsos::wauc_from_os` | WAUC |
| DeLong | `DeLong(labels, candidate, reference)` | Python `MLstatkit.Delong_test`; R `pROC::roc.test(..., method="delong")`; Stata `roccomp` | `Z` (pROC), χ² (Stata), difference in AUC |
| Venkatraman | `Venkatraman(labels, candidate, reference)` | R `pROC::roc.test(..., method="venkatraman")`, `clinfun::roc.perm.test`, `nsROC::compareROCdep` | `E` (pROC), normalized gap (clinfun), `VK` (nsROC) |

`samesame` reports AUROC for `MannWhitneyU`, not `U`. It reports a difference in AUROC for `DeLong`, not `Z` or χ². Compare the statistic, not the field name. The table lists only documented implementations.

## Null hypotheses

| Test | Null in `samesame` | Other descriptions |
|---|---|---|
| `MannWhitneyU` | Group labels are exchangeable across the pooled scores. | Equal distributions, a location shift, a zero median difference, or a rank probability of 0.5 |
| `Dsos` | The candidate sample is not substantively worse than the reference sample. | Not a null of equal distributions |
| `DeLong` | The two AUROC values are equal. | A difference in AUC equal to zero |
| `Venkatraman` | The two ROC curves are identical at every operating point. | The curves are perfectly superposed |

These descriptions agree only under extra assumptions. State the null that the test uses, not the null that another package uses.

## Words to use with care

| Prefer | Avoid or qualify | Reason |
|---|---|---|
| paired, correlated | independent | The paired tests use covariance or within-case swaps. |
| difference in AUROC | difference in discriminatory power | The null is about AUROC values. |
| identical at every operating point | same AUROC | Equal AUROC values do not imply equal curves. |
| sum over rank thresholds | integral | The paired Venkatraman statistic is a sum. |
| adverse shift, worse off | distribution shift | D-SOS does not test equal distributions. |
| weighted AUC (WAUC) | AURC | AURC is a different statistic. |
| AUROC, with `candidate` labeled 1 | unqualified AUC | State which group has label 1. |

## Next steps

- See [Choose a test](../explanation/test-choice.md) to match a method to your decision.
- See [Paired AUROC versus shape](../explanation/paired-auroc-vs-shape.md) to compare `DeLong` with `Venkatraman`.
