# Choose a test

Match the test to the data and the decision. Pick the direction before you see
the result.

## Match the question

| Data | Question | Test | See |
|---|---|---|---|
| Two separate score groups | Do candidate scores tend to rank above or below reference scores? | `rank_shift` | [Guide](compare-score-groups.md), [tutorial](../tutorials/prosper-credit-case-study.md#score-shift) |
| Two separate score groups | Did candidate scores move toward a high-value range linked to harm? | `adverse_shift` | [Guide](compare-score-groups.md), [tutorial](../tutorials/prosper-credit-case-study.md#score-shift) |
| Same cases with binary labels | Does one model rank cases better overall? | `auroc_difference` | [Guide](compare-models.md) |
| Same cases with binary labels | Do the models make different trade-offs across operating points? | `roc_curve_difference` | [Guide](compare-models.md) |
| Competing-risks times and a predicted CIF | Does the predicted curve match the observed curve over a grid of times? | `CIF.band` and `gof_test` | [Guide](monitor-cif.md), [tutorial](../tutorials/prosper-credit-case-study.md#forecast-band) |

## Direction and nulls

`rank_shift` and `auroc_difference` accept `"two-sided"`, `"greater"`, or
`"less"`. `adverse_shift` and `roc_curve_difference` always report `"greater"`.
`CIF.band(...).gof_test` always reports `"two-sided"`.

A familiar test name can hide a different null in another package. Check the
null and the statistic in the [API reference](../reference/api.md). A
non-significant result is not proof of equality or safety.
