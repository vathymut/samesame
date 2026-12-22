# Choose a test

Match the test to the data and the decision. Pick the direction before you see
the result.

## Match the question

| Data | Question | Test | See |
|---|---|---|---|
| Two separate score groups | Do candidate scores tend to rank above or below reference scores? | `rank_shift` | [Guide](compare-score-groups.md), [tutorial](../tutorials/prosper-credit-case-study.md#score-shift) |
| Two separate score groups | Did candidate scores move toward a high-value range linked to harm? | `adverse_shift` | [Guide](compare-score-groups.md), [tutorial](../tutorials/prosper-credit-case-study.md#score-shift) |
| Same cases with binary labels | Does one model rank cases better overall? | `auroc_difference` | [Guide](compare-models.md), [tutorial](../tutorials/prosper-model-comparison.md) |
| Same cases with binary labels | Do the models make different trade-offs across operating points? | `roc_curve_difference` | [Guide](compare-models.md), [tutorial](../tutorials/prosper-model-comparison.md) |
| Competing-risks times and a predicted CIF | Does the predicted curve match the observed curve over a grid of times? | `CIF.band` and `gof_test` | [Guide](monitor-cif.md), [tutorial](../tutorials/prosper-credit-case-study.md#forecast-band) |

## Nulls and directions

A p-value is a probability under a test's null hypothesis. It is not the
probability that the null is true, and it is not the probability that a score
change caused harm. Each test has a different null.

| Test | Null in `samesame` | Direction |
|---|---|---|
| `rank_shift` | Group labels are exchangeable across the pooled scores, with group sizes fixed. | Caller selects |
| `adverse_shift` | No adverse shift: `candidate` is not substantively worse than `reference`. The permutation reference assumes exchangeable labels. | `greater` fixed |
| `auroc_difference` | Asymptotic: the two AUROC values are equal. Permutation assumes scores are exchangeable within each case. | Caller selects |
| `roc_curve_difference` | The two ROC curves are identical at every operating point. The permutation reference assumes scores are exchangeable within each case. | `greater` fixed |
| `CIF.band(...).gof_test` | The observed cause-specific CIF equals the predicted CIF at every evaluated grid time. | `two-sided` fixed |

The permutation reference describes how resamples are drawn; it can be stronger
than the stated null. The tests answer different questions: scores can change in
rank without a harmful shift.

## What the p-value counts

Permutation and wild-bootstrap tests count the observed configuration, so their
p-values are never zero. The default asymptotic inference for `auroc_difference`
uses a normal approximation and does not resample; a boundary case can report a
boundary p-value. Do not read that value as strong evidence.

A small p-value is evidence against the null. A large p-value means the data do
not show enough evidence against it; it is not proof of equality, safety, or
absence of harm.

A familiar test name can hide a different null in another package; check the
null and statistic in the [API reference](../reference/api.md).
