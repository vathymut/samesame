# Tutorial: Quickstart

New data can change scores without making anyone worse off. This quickstart shows two checks: whether scores tend to be higher in the group under review, and whether a measure tied to a concern has moved in the harmful direction.

Install `samesame`:

```bash
python -m pip install samesame
```

## 1. Set up the groups

Each number is one application's predicted risk. `candidate` is the group under review; `reference` is the baseline. In this example, higher risk means more concern.

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

test = ss.MannWhitneyU(candidate, reference)
```

## 2. Set the options and run the test

The test keeps the scores fixed and shuffles which group each score belongs to. It compares the observed ranking with rankings from those shuffled groups. Pass `seed` and `n_permutations` to `.permutation()` to control the sampled run.

```python
shift = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
```

## 3. Read the result

```python
print(f"{shift.pvalue:.3f} {shift.statistic:.4f}")
```

Expected output: `0.056 0.9375`. The candidate scores tend to rank higher than the reference scores, a cue to check whether that ranking maps to worse outcomes.

`shift.statistic` is the observed AUROC. Use `test.statistic` to read it before you resample.

## 4. Check a direction linked to harm

Use `Dsos` when you have chosen a value that is tied to an outcome you care about. It expects higher values to mean more harm. If lower values mean worse outcomes, reverse their sign before testing.

```python
test = ss.Dsos(candidate, reference)
harm = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(f"{harm.pvalue:.3f}")
```

Expected output: `0.028`. This check focuses on the high-risk end of the scores, not the average. A small p-value is evidence against the label-exchangeability null, and a cue to check whether the shifted scores map to worse outcomes.

Both checks use the same `candidate` and `reference` scores. Only the question changed: one asks about rank separation, and the other asks about the harmful tail.

For real model scores, use predictions from cases the model did not train on. See [API: Testing](../reference/testing.md) for the example environment and reproducibility settings.

For other questions, see [Choose a test](../explanation/test-choice.md). For an example using reported outcomes, see [Compare outcomes](check-drug-efficacy.md).
