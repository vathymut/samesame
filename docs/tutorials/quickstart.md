# Tutorial: Quickstart

You are on call. Four new scores land in front of you. Three sit above every baseline score. The fourth beats three of the four. The alert asks one question: did anything harmful happen, or did the scores only move?

Do not ask one test to answer both parts. `samesame` asks one question per call, and each result tells you one part of the story:

- `rank_shift` asks whether candidate scores tend to rank higher or lower overall. This is the AUROC / Mann-Whitney U view.
- `adverse_shift` (the D-SOS test) asks whether scores moved into the high-value tail that means harm.

This quickstart uses eight predicted-risk scores. `candidate` is the group under review and `reference` is the baseline.

**Decision:** do the new scores only rank higher, or has the harmful tail moved as well?

## Install

```bash
python -m pip install samesame
```

## 1. Set up the groups

Each number is one application's predicted risk. Higher risk means more concern. Put the two groups side by side first. The eye sees a near-clean gap. The tests will tell you how much that gap is worth.

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

```

## 2. Ask whether ranking changed

The test keeps the scores fixed and shuffles which group each score belongs to. It compares the observed ranking with rankings from those shuffled groups. Pass `seed` and `n_permutations` to control the sampled run.

```python
shift = ss.rank_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
```

## 3. Read the result

```python
print(f"{shift.pvalue:.3f} {shift.statistic:.4f}")
```

Expected output: `0.056 0.9375`. The candidate scores tend to rank higher than the reference scores. The ranking result leans one way. It does not convict.

The p-value sits just above the usual 0.05 threshold, on a sample of only eight scores. Treat it as a cue to check outcomes. Do not treat it as a conclusion about harm.

`shift.statistic` is the observed AUROC, with `candidate` labeled 1. A value of `0.5` means neither group tends to rank above the other; `1.0` means every candidate score outranks every reference score.

## 4. Ask whether the harmful tail moved

Now ask the sharper question. Use `adverse_shift` when you have chosen a value tied to an outcome you care about. It checks the high-value tail, not the average. Higher values must mean more harm. If lower values mean worse outcomes, reverse their sign before testing.

```python
harm = ss.adverse_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"{harm.pvalue:.3f}")
```

Expected output: `0.028`. This p-value is below 0.05. The tail test found what the rank test only hinted at. A small p-value is evidence against the label-exchangeability null. It is a cue to check whether the shifted scores map to worse outcomes. It is not, by itself, proof of harm.

**What we learn:** same eight scores, two questions, two answers. `rank_shift` says the groups lean apart (`p = 0.056`). `adverse_shift` says the harmful tail moved (`p = 0.028`). The second question is the one the decision needs.

For real model scores, use predictions from cases the model did not train on. See [API: Testing](../reference/testing.md) for the example environment and reproducibility settings.

For other questions, see [Choose a test](../explanation/test-choice.md). Next, take the same two questions to real patients: [Compare outcomes](check-drug-efficacy.md) asks them of 70 reported relief scores.

For model-monitoring questions, continue with [Monitor model scores](monitor-credit.md).
