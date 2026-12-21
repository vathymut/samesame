# Nulls and p-values

A p-value is a probability under a test's null hypothesis. It is not the
probability that the null is true, and it is not the probability that a score
change caused harm. Each test in `samesame` has a different null.

## What each test asks

| Test | Null in `samesame` | Direction |
|---|---|---|
| `rank_shift` | Group labels are exchangeable across the pooled scores, with group sizes fixed. | Caller selects |
| `adverse_shift` | The candidate sample is not substantively worse than the reference sample. The permutation reference uses exchangeable group labels. | `greater` fixed |
| `auroc_difference` | The two AUROC values are equal. | Caller selects |
| `roc_curve_difference` | The two ROC curves are identical at every operating point. | `greater` fixed |
| `CIF.band(...).gof_test` | The observed cause-specific CIF equals the predicted CIF at every evaluated grid time. | `two-sided` fixed |

These questions agree only under extra assumptions. Group labels can be
non-exchangeable because the groups differ in rank order, without any movement
toward harm.

## What the p-value counts

Permutation tests compare the observed statistic with shuffled data; the
observed configuration contributes to the tail count, so a permutation p-value
is never zero. `auroc_difference` uses a normal approximation by default and
does not resample; a boundary case can report a boundary p-value, which is not
strong evidence.

`CIF.band(...).gof_test` uses a wild-bootstrap p-value that is never zero.
`level` changes the band, not the p-value.

A small p-value is evidence against the null. A large p-value means the data do
not show enough evidence against the null. It does not prove equality, safety,
or absence of harm.

## A score change is not harm

Before you run an adverse-shift test:

- Choose a score that reflects the concern you want to catch.
- Make higher values mean more harm. Reverse the sign when lower values are
  worse.
- Use out-of-sample scores. Mixing in-sample and out-of-sample scores voids the
  test.
- Pick the direction before you see the result.

Scores, calibration, and outcomes are separate checks. A test describes score
behavior under a stated null. It does not replace a check against outcomes.

## See it in the examples

Run both two-sample tests on the [drug-relief data](../guides/compare-score-groups.md),
or see a rank shift without a harm signal in [tutorial Act 1](../tutorials/prosper-credit-case-study.md#score-shift).
Exact rules are in the [API reference](../reference/api.md).
