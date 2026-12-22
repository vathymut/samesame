# Nulls and p-values

A p-value is a probability under a test's null hypothesis. It is not the
probability that the null is true, and it is not the probability that a score
change caused harm. Each test in `samesame` has a different null.

## What each test asks

| Test | Null in `samesame` | Direction |
|---|---|---|
| `rank_shift` | Group labels are exchangeable across the pooled scores, with group sizes fixed. | Caller selects |
| `adverse_shift` | No adverse shift: `candidate` is not substantively worse than `reference`. The permutation reference assumes exchangeable labels. | `greater` fixed |
| `auroc_difference` | Asymptotic: the two AUROC values are equal. Permutation assumes scores are exchangeable within each case. | Caller selects |
| `roc_curve_difference` | The two ROC curves are identical at every operating point. The permutation reference assumes scores are exchangeable within each case. | `greater` fixed |
| `CIF.band(...).gof_test` | The observed cause-specific CIF equals the predicted CIF at every evaluated grid time. | `two-sided` fixed |

The permutation reference describes how resamples are drawn. It can be stronger
than the stated null. The tests also answer different questions: scores can
change in rank without a harmful shift.

## What the p-value is counting

Permutation and wild-bootstrap tests count the observed configuration, so their
p-values are never zero. The default asymptotic inference for `auroc_difference`
uses a normal approximation and does not resample; a boundary case can report a
boundary p-value. Do not read that value as strong evidence.

A small p-value is evidence against the null. A large p-value means the data do
not show enough evidence against it; it is not proof of equality, safety, or
absence of harm.

## A score change is not harm

Before you run an adverse-shift test:

- Choose a score that reflects the concern you want to catch.
- Make higher values mean more harm. Reverse the sign when lower values are
  worse.
- Use out-of-sample scores. Do not mix in-sample and out-of-sample scores.
- Pick the direction before you see the result.

A score test does not replace a check against outcomes.
