# Choose a test

Match the test to the data and the decision. Pick the direction before you see
the result.

## Start with the data

1. **Do you have known outcomes for the same cases?** Use a paired test to
   compare two models. Without labels, compare two groups of scores.
2. **Is the concern harm in one direction, or any difference?** A one-sided test
   asks about one direction. A two-sided test asks whether a difference exists.
3. **Do you have right-censored times with competing events?** Use the CIF band
   and goodness-of-fit workflow.

## Match the question

| Data | Question | Test | See |
|---|---|---|---|
| Two separate score groups | Do candidate scores tend to rank above or below reference scores? | `rank_shift` | [Guide](compare-score-groups.md), [tutorial Act 1](../tutorials/prosper-credit-case-study.md#act-1) |
| Two separate score groups | Did candidate scores move toward a high-value range linked to harm? | `adverse_shift` | [Guide](compare-score-groups.md), [tutorial Act 1](../tutorials/prosper-credit-case-study.md#act-1) |
| Same cases with binary labels | Does one model rank cases better overall? | `auroc_difference` | [Guide](compare-models.md), [tutorial Act 3](../tutorials/prosper-credit-case-study.md#act-3) |
| Same cases with binary labels | Do the models make different trade-offs across operating points? | `roc_curve_difference` | [Guide](compare-models.md), [tutorial Act 3](../tutorials/prosper-credit-case-study.md#act-3) |
| Competing-risks times and a predicted CIF | Does the predicted curve match the observed curve over a grid of times? | `CIF.band` and `gof_test` | [Guide](monitor-cif.md), [tutorial Act 4](../tutorials/prosper-credit-case-study.md#act-4) |

## Direction

`rank_shift` and `auroc_difference` accept `"two-sided"`, `"greater"`, or
`"less"`. `adverse_shift` and `roc_curve_difference` take no `alternative` and
always report `"greater"`. `CIF.band(...).gof_test` always reports
`"two-sided"`.

A familiar test name can hide a different null in another package. Check the
null and the statistic. See [Nulls and p-values](../concepts/nulls-and-p-values.md)
and the [API reference](../reference/api.md).

A non-significant result is not proof of equality or safety. It means the data
do not show enough evidence for the tested alternative.
