# Compare score groups

Use two-sample tests when you have scores for two separate groups and no known
outcomes for the same cases. Put the group under review in `candidate` and the
baseline in `reference`.

`rank_shift` asks whether the groups differ in rank order. `adverse_shift` asks
whether `candidate` moved toward a high-value range that means harm.

## Before you test

- Choose a score that reflects the concern you want to catch.
- Make higher values mean more harm. Reverse the sign when lower values are
  worse.
- Use out-of-sample scores. Do not mix in-sample and out-of-sample scores.
- Pick the direction before you see the result.

## Compare both questions

This example uses 70 patient-reported relief scores. Higher scores mean better
relief. The first 28 scores are the reference treatment, Armanaleg. The
remaining 42 are the candidate treatment, Bowl.

```python
--8<-- "code/compare_score_groups.py:setup"
```

`rank_shift` is two-sided by default:

```python
--8<-- "code/compare_score_groups.py:rank"
```

```text
rank_shift: p-value=0.25
```

Relief is a good outcome, so lower scores mean worse outcomes. Follow the
checklist above and negate both arrays before testing. The sign reversal keeps
the same groups and changes only the score direction.

```python
--8<-- "code/compare_score_groups.py:harm"
```

```text
adverse_shift: p-value=0.15
```

`adverse_shift` is the D-SOS test. It is one-sided and looks for movement into
the harmful tail.

## Read the result

These data do not show enough evidence against either null. The tests answer
different questions: a group can differ in rank order without moving toward
harm. A score test does not replace checks against outcomes or calibration.

See [Nulls and p-values](../concepts/nulls-and-p-values.md) and the
[`rank_shift`](../reference/api.md#samesame.rank_shift) and
[`adverse_shift`](../reference/api.md#samesame.adverse_shift) API entries.
