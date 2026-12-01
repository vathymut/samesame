# How the harm test works

**Purpose:** explain why `Dsos` focuses on the high end of a measure.
**Read this when:** you want to understand the test's reasoning or its formula.
**Prerequisites:** read [Benign vs harmful shift](benign-vs-harmful-shift.md) first to choose what counts as harm.

The group mean can stay nearly the same while a small number of cases move into a worrying range. `Dsos` gives more attention to that high-value tail. Before using it, make sure higher values really do mean more harm.

```mermaid
graph TD
  A[Values in both groups] --> B[Make higher values mean more harm]
  B --> C[Check cases flagged at different cutoffs]
  C --> D[Focus on rare high values in the reference group]
  D --> E[Permute group labels; keep values fixed]
  E --> F[Read the p-value for movement toward harm]
```

## 1. Why use a separate measure?

AUROC summarizes how well values separate the two groups across the full range. That makes it useful for finding a broad change in ranking, but it does not focus on the part of the range where a particular harm may occur.

For a harm check, you may care most about values in the new group that are rare in the reference group. Those values make up the high-score tail. `Dsos` gives this tail more weight.

`Dsos` uses a tail-weighted AUC. It gives more weight to thresholds that only flag a small share of the reference group.

![Source versus tail-shifted target densities with extra mass at high scores.](../assets/hist-shift-vs-harm.svg)

The statistic $T$ increases when more of the group under review falls in ranges that are uncommon in the reference group. That is the signal the test is designed to detect.

## 2. From ROC intuition to the weighted statistic

Choose a threshold `t` on the score after you have set its direction so higher values mean more harm:

- $\operatorname{FPR}(t) = P(S > t \mid \text{source})$ is the false positive rate: the share of the reference group above `t`.
- $\operatorname{TPR}(t) = P(S > t \mid \text{target})$ is the true positive rate: the share of the group under review above `t`.

Changing `t` traces the ROC curve. At each cutoff, the curve compares how many cases in each group would be flagged.

Plain AUROC weights the curve uniformly:

$$
\operatorname{AUROC} = \int \operatorname{TPR}(t)\, d\operatorname{FPR}(t).
$$

The harm statistic $T$ gives more weight to cutoffs that flag few cases in the reference group:

$$
T = \int \operatorname{TPR}(t)\,\left[1-\operatorname{FPR}(t)\right]^2\, d\operatorname{FPR}(t).
$$

![Tail weight versus uniform weight across false positive rate. The uniform AUROC weight stays at 1. The Dsos weight falls from 1 to 0 as FPR rises.](../assets/tail-weight.svg)

AUROC gives equal weight across thresholds. The squared weight in $T$ gives more weight to the low-FPR end, where few reference cases are flagged.

The term $1-\operatorname{FPR}(t)$ is the share of the reference group at or below `t`. The weight is largest when very few reference cases are above the cutoff.

`Dsos` computes $T$, then compares it with the permutation distribution formed by permuting group labels while keeping scores and weights fixed. The one-sided alternative is `greater`: it tests whether $T$ is unusually high under the label-exchangeability null (equal score distributions). Higher values must mark more harm. A small p-value is evidence against that null, not proof of harm in the real world.

## 3. Same permutation idea, different question

| | `MannWhitneyU` | `Dsos` |
|---|---|---|
| Question | Do values tend to rank higher in one group? | Did the group under review move into the high-value range linked to harm? |
| What is permuted? | Group labels; scores stay fixed | Group labels; scores stay fixed |
| Statistic | Two-sided AUROC | One-sided tail-weighted AUC $T$ |
| Use when | You want a broad check for a change in ranking | You have a specific concern about movement into the high-value tail |
| What it may miss | It is not harm-specific and can miss changes that do not alter ranking | It focuses on the tail and can miss other kinds of change |

1. Keep the scores fixed in both tests.
2. Permute the group labels in both tests.
3. Treat each test as a separate question.

Use `MannWhitneyU` to check for a broad change in ranking. Use `Dsos` when you have a defined concern about the high-value tail. Neither result alone tells you what happened to real-world outcomes.

## Next steps

1. Follow [Compare outcomes](../tutorials/check-drug-efficacy.md) to orient a real measure.
2. Follow [Monitor model scores](../tutorials/monitor-credit.md) for different kinds of model output.
3. Revisit [Benign vs harmful shift](benign-vs-harmful-shift.md) to choose the question.

## Reference

Kamulete, V. M. (2022). *Test for non-negligible adverse shifts* (D-SOS). Proceedings of UAI, PMLR 180:959–968.

--8<-- "snippets/abbreviations.txt"
