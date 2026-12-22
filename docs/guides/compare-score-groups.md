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

See [Choose a test](choose-a-test.md#nulls-and-directions) and the
[`rank_shift`](../reference/api.md#samesame.rank_shift) and
[`adverse_shift`](../reference/api.md#samesame.adverse_shift) API entries.

## Weight for overlap

Use overlap weights when two groups share some feature profiles and you want to
compare scores over that shared support. Weights give less influence to
profiles that are rare in the other group. They cannot create overlap where
none exists.

Estimate calibrated group probabilities out of fold. Pass `P(candidate | x)`
for the candidate rows as `p_candidate` and for the reference rows as
`p_reference`. These probabilities are not the scores under test.

Build weights with
`OverlapWeights.from_probs(p_candidate, p_reference, shrinkage=0.5)`. The
default gives symmetric overlap weights; `0.0` uses the full density ratio, and
`1.0` gives equal weights.

Check `weights.ess` before you interpret a weighted p-value. It returns Kish
effective sizes as `(candidate, reference)`. A small effective size means that
few profiles carry most of the weight, so the comparison has little support.

Pass the object to `rank_shift` or `adverse_shift` with `overlap_weights=`. The
test keeps the weights fixed during permutation. The p-value does not account
for uncertainty in the estimated probabilities. It is not a test of covariate
balance and not a causal effect estimate.

See the [`OverlapWeights`](../reference/api.md#samesame.OverlapWeights) API entry
for the formula and validation rules.
