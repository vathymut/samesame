# How the harm test works

**Purpose:** explain the statistic behind `Dsos`.
**Read this when:** you need intuition for tail focus or the formal definition.
**Prerequisites:** read Benign vs harmful shift first. It defines the question and orientation.

## 1. Intuition: why a separate statistic?

A shift alone does not prove harm. Read [Benign vs harmful shift](benign-vs-harmful-shift.md) for the split. Plain AUROC weights each part of the ranking equally. It serves as a shift screen. It does not target harm.

Harm monitoring targets `target` movement into regions that `source` rarely reaches. Those regions form the harmful high-score tail. `Dsos` upweights that tail.

`Dsos` uses a tail-weighted AUC. It upweights thresholds with low `source` FPR. Mass in the low-FPR tail moves the statistic more than mass in high-FPR regions.

## 2. From ROC intuition to the weighted statistic

Fix a threshold `t` on the oriented score $S$:

- $\operatorname{FPR}(t) = P(S > t \mid \text{source})$ is the share of `source` above `t`.
- $\operatorname{TPR}(t) = P(S > t \mid \text{target})$ is the share of `target` above `t`.

Sweeping $t$ traces the ROC curve.

Plain AUROC weights the curve uniformly:

$$
\operatorname{AUROC} = \int \operatorname{TPR}(t)\, d\operatorname{FPR}(t).
$$

The harm statistic $T$ upweights thresholds that are rare in `source`:

$$
T = \int \operatorname{TPR}(t)\,\left[1-\operatorname{FPR}(t)\right]^2\, d\operatorname{FPR}(t).
$$

The term $1-\operatorname{FPR}(t)$ is the share of `source` at or below $t$. The weight peaks when `source` FPR approaches zero. The weight falls to zero when all `source` scores exceed it. `target` mass in the low-FPR tail raises $T$.

`Dsos` computes $T$. It compares $T$ against a permutation null. The null shuffles `source` and `target` labels. Scores stay fixed. Overlap weights stay fixed. The p-value uses the one-sided `greater` alternative. Higher scores mark more harm.

## 3. Same permutation idea, different question

| | `MannWhitneyU` | `Dsos` |
|---|---|---|
| Question | Is target-over-source AUROC different from 0.5? | Did `target` move into the harmful high-score tail? |
| Permutation null | Labels are interchangeable, scores stay fixed | Labels are interchangeable, scores stay fixed |
| Statistic | Two-sided AUROC | One-sided tail-weighted AUC $T$ |
| Use when | You need a general shift screen | Tail movement warrants action |
| Blind spots | It misses shape changes near AUROC 0.5. It is not harm-specific | It targets the tail. It misses other shifts |

1. Hold scores fixed in both tests.
2. Shuffle labels in both tests.
3. Run the tests as separate questions.

## Next steps

1. Run [Compare outcomes](../get-started/check-drug-efficacy.md).
2. Run [Monitor model scores](../get-started/monitor-credit.md).
3. Read [Benign vs harmful shift](benign-vs-harmful-shift.md).

## Reference

Kamulete, V. M. (2022). *Test for non-negligible adverse shifts* (D-SOS). Proceedings of UAI, PMLR 180:959–968.
