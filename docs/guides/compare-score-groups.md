# Compare score groups

Use two-sample tests when you have scores for two separate groups and no known
outcomes for the same cases. Put the group under review in `candidate` and the
baseline in `reference`.

`rank_shift` asks whether the groups differ in rank order. `adverse_shift` asks
whether `candidate` moved toward a high-value range that means harm.

## Compare both questions

This example uses 70 patient-reported relief scores. Higher scores mean better
relief. The first 28 scores are the reference treatment, Armanaleg. The
remaining 42 are the candidate treatment, Bowl.

```python
--8<-- "code/compare_score_groups.py:setup"
```

`rank_shift` is two-sided by default. It checks whether group labels are
exchangeable across the pooled scores.

```python
--8<-- "code/compare_score_groups.py:rank"
```

```text
rank_shift: p-value=0.25, AUROC=0.4171
```

The statistic is AUROC, with `candidate` labeled 1. A value of 0.5 means no
rank separation. The p-value is 0.25, so the data do not show clear evidence of
a rank difference.

Relief is a good outcome, so lower scores mean worse outcomes. `adverse_shift`
requires higher values to mean more harm. Negate both arrays before testing.
The sign reversal keeps the same groups and changes only the score direction.

```python
--8<-- "code/compare_score_groups.py:harm"
```

```text
adverse_shift: p-value=0.15, statistic=0.1110
```

`adverse_shift` is the D-SOS test. It is one-sided, reports `"greater"`, and
uses a tail-weighted AUC, not AUROC. The p-value is 0.15, so the data do not
show clear evidence of movement into the low-relief tail.

## Read the result

A p-value above 0.05 is not proof of equality or safety. These data do not show
enough evidence against either null. The tests answer different questions: a
group can differ in rank order without moving toward harm. Use out-of-sample
scores when you test model scores.

For the credit-data version of these two calls, run [tutorial Act 1](../tutorials/prosper-credit-case-study.md#act-1).
See [Nulls and p-values](../concepts/nulls-and-p-values.md), the
[`rank_shift`](../reference/api.md#samesame.rank_shift) API entry, and the
[`adverse_shift`](../reference/api.md#samesame.adverse_shift) API entry.
