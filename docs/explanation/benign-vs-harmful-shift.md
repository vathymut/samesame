# Benign vs harmful shift

A difference between the score distributions of the reference sample
(`source`) and the sample under review (`target`) can be detectable without
being harmful. Monitoring often needs a narrower question: did a score tied to
the outcome move in the direction you marked harmful? No single score sees the
whole shift — one score can miss a change another catches (see [Four scores,
two splits](../examples/iris-four-scores.md)).

## Why equality tests can raise unhelpful alarms

Tests of equal score distributions ask whether source and target match; they
do not ask whether a difference matters. With enough observations,
even a small, harmless difference yields a small p-value. When every
such alarm triggers retraining, teams spend effort without improving
outcomes. Polyzotis et al. (2019) put it directly: distribution tests at
ML scale are "too sensitive and also uninformative." The harm test takes a
narrower view: it tests movement toward a tail you oriented as harmful before
testing.

## A test for no adverse shift

`harm_pvalue` tests the null of no adverse shift toward higher scores:
target has not moved farther into the harmful tail.
It does not test whether source and target score distributions are identical
(Kamulete, 2022). The question recalls clinical noninferiority, but it is not
that test: it makes no assumption about the score distribution and sets no
prespecified harm margin.

Pick one score — risk, error, confidence, or outlier score — and orient it so
higher values mean more harm. Negate scores when lower values mean more harm:
for example, pass higher risk as-is and lower confidence as `-score`. Choose
that orientation from the score's meaning, never from the p-values.

--8<-- "snippets/out-of-sample-warning.txt"

A small p-value is evidence against the no-adverse-shift null in the
oriented direction. A large p-value does not establish equivalence or
prove that target is fine.

## What that focus costs

`shift_pvalue` uses ROC AUC: it tests whether a randomly chosen target score
tends to rank above a randomly chosen source score more or less often than
chance. It is not an omnibus test: distributions can differ in shape while
their AUC stays at chance (`0.5`).
`harm_pvalue` gives more weight to thresholds the source rarely exceeds. The
ROC form is in [How the harm test works](harmful-shift-statistic.md). That
focus is the trade-off: a tail test can miss shifts elsewhere, including ones
you still care about. Run the two tests
separately: a detectable shift is not automatically harmful.

## How the two tests fit

- Use `shift_pvalue` as a two-sided screen for rank-based discrimination.
- Use `harm_pvalue` when only movement toward the harmful tail warrants
  action; negate scores when lower values mean more harm.
- Both hold scores fixed and permute group labels. A small p-value means the
  observed statistic would be unusual if source and target labels were
  interchangeable, not a measure of business impact.

See [How the harm test works](harmful-shift-statistic.md) for the ROC
derivation. For the two-test workflow, see
[Get started](../examples/tutorials/get-started.md); for the same question
with no model, see [Is the new drug good enough?](../examples/trials/check-drug-efficacy.md);
for risk, confidence, and error side by side, see
[Monitor a credit model](../examples/credit/monitor-credit.md).

## References

Kamulete, V. M. (2022). *Test for non-negligible adverse shifts.*
Proceedings of UAI, PMLR 180:959-968.
Polyzotis, N. et al. (2019). *Data validation for machine learning.*
Proc. MLSys 1:334-347.
