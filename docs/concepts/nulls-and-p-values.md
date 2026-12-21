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
toward harm. See [Choose a test](../guides/choose-a-test.md) for the routing
table.

## What the p-value counts

**Permutation tests** compare the observed statistic with statistics from
shuffled data. Two-sample tests shuffle group labels across the pooled scores.
Paired tests swap candidate and reference scores within each case. The observed
configuration contributes to the tail count, so a permutation p-value is never
zero.

**Asymptotic inference** is the default for `auroc_difference`. It uses a
normal approximation, does not resample, and ignores `seed`, `n_permutations`,
and `batch`. At a boundary, such as equal AUROCs of 1, it reports a boundary
p-value. Do not read that value as strong evidence.

**Wild bootstrap** is used by `CIF.band(...).gof_test`. Its p-value is
`(1 + count) / (n_bootstrap + 1)`, so it is never zero. `level` changes the
band, not the p-value.

A small p-value is evidence against the null. A large p-value means the data do
not show enough evidence against the null. It does not prove equality, safety,
or absence of harm.

## Same data, different null

The same scores can reject one null and support another. Here every candidate
score is at or below every reference score, and higher values mean more harm.
The candidate group is safer.

```python
--8<-- "code/nulls_and_p_values.py:setup"
```

```python
--8<-- "code/nulls_and_p_values.py:tests"
```

```text
rank_shift: p=0.0166, AUROC=0.0200
adverse_shift: p=1.0000, statistic=0.0000
```

`rank_shift` is two-sided, so the lower candidate scores produce a small
p-value. `adverse_shift` is one-sided and looks for movement toward the harmful
high end. Lower candidate scores are evidence against adverse shift, so its
p-value is 1. The tests ask different questions.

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

## Next steps

- Run both tests on the drug-relief data in [Compare score groups](../guides/compare-score-groups.md)
  and on the Prosper cohorts in [tutorial Act 1](../tutorials/prosper-credit-case-study.md#act-1).
- See the [API reference](../reference/api.md) for exact rules.
