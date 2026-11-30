# How the harm test works

**Purpose:** explain the statistic behind `Dsos`.
**Read this when:** you need intuition for tail focus or the formal definition.
**Prerequisites:** read [Benign vs harmful shift](benign-vs-harmful-shift.md) first. It defines the question and orientation.

Harm hides in the tail. Plain averages miss the tail. `Dsos` looks where harm lives.

```mermaid
graph TD
  A[Source and target scores] --> B[Orient score so higher means more harm]
  B --> C[Trace ROC curve]
  C --> D[Upweight low-FPR tail]
  D --> E[Shuffle labels with scores fixed]
  E --> F[Read one-sided p-value]
```

## 1. Intuition: why a separate statistic?

Plain AUROC weights each part of the ranking equally. That makes a good shift screen. It does not target harm. Harm needs its own lens.

Harm monitoring targets `target` movement into regions that `source` rarely reaches. Those regions form the harmful high-score tail. `Dsos` upweights that tail.

`Dsos` uses a tail-weighted AUC. It upweights low-FPR thresholds in `source`.

![Source versus tail-shifted target densities with extra mass at high scores.](../assets/hist-shift-vs-harm.svg)

`target` mass where `source` is thin drives $T$. That is the harm signal.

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

![Tail weight versus uniform weight across false positive rate. The uniform AUROC weight stays at 1. The Dsos weight falls from 1 to 0 as FPR rises.](../assets/tail-weight.svg)

Uniform AUROC weights every threshold equally. The squared weight favours the low-FPR tail.

The term $1-\operatorname{FPR}(t)$ is the share of `source` at or below $t$. The weight peaks near zero `source` FPR.

`Dsos` computes $T$. It compares $T$ against a permutation null. The null shuffles `source` and `target` labels with scores and weights fixed. The p-value uses the one-sided `greater` alternative. Higher scores mark more harm.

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

Averages miss the tail. `Dsos` does not. Use the screen for shift and the tail test for harm.

## Next steps

1. Run [Compare outcomes](../tutorials/check-drug-efficacy.md).
2. Run [Monitor model scores](../tutorials/monitor-credit.md).
3. Read [Benign vs harmful shift](benign-vs-harmful-shift.md).

## Reference

Kamulete, V. M. (2022). *Test for non-negligible adverse shifts* (D-SOS). Proceedings of UAI, PMLR 180:959–968.

--8<-- "snippets/abbreviations.txt"
