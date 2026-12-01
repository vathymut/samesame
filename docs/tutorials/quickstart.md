# Tutorial: Quickstart

**Purpose:** run your first shift test in 2 minutes.
**You need:** Python 3.12 or later, `numpy`, and `samesame`.
**You learn:** make holder, configure holder, call holder, read `pvalue`.
**Prerequisites:** none. Read [Choose a test](../explanation/test-choice.md) next to match your question to a test.

You hold two samples and two questions: did it shift? Did it get worse? You get both answers in four steps. You run one screen for shift and one test for harm.

Install the package:

```bash
python -m pip install samesame
```

## 1. Make holder with data

A score is one number for each item. `source` holds reference scores. `target` holds scores under review. Higher risk marks more harm here. You will reuse this pattern.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
```

## 2. Configure holder

Configuration fixes randomness and returns a new holder. The old holder stays unchanged. Fix both the seed and number of permutations to repeat a permutation test.

```python
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
```

Use `np.random.default_rng(12345)` in tutorials and reports. This example uses 9999 permutations. See [Report a result](../how-to/report-a-result.md) for the fields to record.

## 3. Call holder and read `pvalue`

```python
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.056` and AUROC `0.94`. The result supplies weak evidence of shift, not proof of harm.

## 4. Test harm when direction matters

Use `Dsos` only when higher scores mean more harm. Pass them as-is in this example. If lower scores mean more harm, negate them first; [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) explains how to choose the direction.

```python
test = ss.Dsos(source, target)
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
harm = test()
print(harm.pvalue)
```

## Expected outcome and troubleshooting

- If scores come from a model, use held-out, out-of-bag, or cross-fitted predictions—not predictions on training observations. See [Monitor model scores](monitor-credit.md) for an example.
- Fix `seed` and `n_permutations` so reruns match. See [Report a result](../how-to/report-a-result.md) for what to record.

**Recap:** you ran a shift screen and a harm test with the same four steps. Pick the score for meaning, orient it before you test, and score it out of sample. Carry this rhythm into every test.

## Next steps

1. Read [Choose a test](../explanation/test-choice.md) to match the test to your question.
2. Read [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) to choose and orient a harm score.
3. Run [Test synthetic shift](synthetic-shift.md) for an offline check without HELOC data.
4. Run [Compare outcomes](check-drug-efficacy.md) for outcomes without models.
5. Run [Monitor model scores](monitor-credit.md) for deployed models.
6. Read [Report a result](../how-to/report-a-result.md) to record a reproducible result.

--8<-- "snippets/abbreviations.txt"
