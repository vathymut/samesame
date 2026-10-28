# How the harm test works

## Why a separate harm test

An observed score shift may be harmless. This page explains `test_harm`, which
compares a reference group (`source`) with a group under review (`target`). See
[Benign vs harmful shift](benign-vs-harmful-shift.md) for the null of no adverse
shift and guidance on which test to use.

First recode the score so larger values mean more harm. If
lower values are worse, pass `worse="lower"`; the test flips the sign before
applying the same statistic. Choose the direction from the score's meaning,
not from the p-values.

## Tail-focused separation

Fix a threshold `t`. `FPR` (false positive rate) is the share of source scores
above `t`. `TPR` (true positive rate) is the share of target scores above `t`.
Sweep `t` from high to low to trace the ROC curve. Formally, for the recoded score `S`:

\[
\operatorname{FPR}(t) = P(S > t \mid \text{source}),
\qquad
\operatorname{TPR}(t) = P(S > t \mid \text{target}).
\]

The ordinary shift statistic is ROC AUC, the area under the receiver operating
characteristic curve. Each part of the `FPR` range contributes equally. The harm
statistic gives more weight to thresholds the source rarely exceeds:

\[
\operatorname{AUC} = \int \operatorname{TPR}(t)\,d\operatorname{FPR}(t),
\qquad
T = \int \operatorname{TPR}(t)\,[1-\operatorname{FPR}(t)]^2\,
    d\operatorname{FPR}(t).
\]

`T` is the weighted AUC reported by `test_harm`. Since `1 - FPR(t)` is
the share of source scores at or below the threshold, the weight is largest
where few source scores clear it — it is `1` where no source score clears
the threshold and falls to `0` where all do. Target scores that enter this
rare tail move `T` more than shifts where source scores are common.

Read `T` against its permutation null — the distribution from shuffling
group labels — not against `0.5`. The weights change the scale, so `0.5`
is no longer the chance baseline.

## Same samples, different question

Both tests hold scores fixed and permute the source and target labels.
`test_shift` uses a two-sided ROC AUC statistic to test for rank-based
separation. `test_harm` uses the tail-focused threshold weights above and a
one-sided alternative.

Full signatures are in [Shift testing](../api/testing.md). A complete workflow
is in [Get started](../examples/tutorials/get-started.md).

## Reference

Kamulete, V. M. (2022). *Test for non-negligible adverse shifts* (D-SOS).
Proceedings of UAI, PMLR 180:959-968.
[PMLR](https://proceedings.mlr.press/v180/kamulete22a.html) and
[arXiv:2107.02990](https://arxiv.org/abs/2107.02990).
