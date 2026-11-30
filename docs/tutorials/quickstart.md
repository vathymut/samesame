# Tutorial: Quickstart

**Purpose:** run your first shift test in 2 minutes.
**You need:** Python 3.12 or later, `numpy`, and `samesame`.
**You learn:** make holder, configure holder, call holder, read `pvalue`.
**Prerequisites:** none. Read [Before you test](before-you-test.md) next for the checklist, then [Choose a test](../explanation/test-choice.md) for test choice.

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

Configuration fixes randomness and returns a new holder. The old holder stays unchanged. Fixed seeds make reruns match.

```python
test = test.set_permutation(seed=np.random.default_rng(12345))
```

Use `np.random.default_rng(12345)` in tutorials and reports. See [Report a result](../how-to/report-a-result.md) for the report fields.

## 3. Call holder and read `pvalue`

```python
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.056` and AUROC `0.94`. The result supplies weak evidence of shift, not proof of harm.

## 4. Test harm when direction matters

Use `Dsos` for a score with a defined harmful direction. See [Before you test](before-you-test.md) for orientation.

```python
test = ss.Dsos(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
harm = test()
print(harm.pvalue)
```

## Expected outcome and troubleshooting

- Scores must stay out of sample. See [Before you test](before-you-test.md).
- Fix `seed` and `n_permutations` so reruns match. See [Report a result](../how-to/report-a-result.md).

**Recap:** you ran a shift screen and a harm test with the same four steps. Pick the score for meaning, orient it before you test, and score it out of sample. Carry this rhythm into every test.

## Next steps

1. Read [Before you test](before-you-test.md). It defines orientation and inputs.
2. Read [Choose a test](../explanation/test-choice.md). It matches the test to the question.
3. Run [Test synthetic shift](synthetic-shift.md) for an offline check without HELOC data.
4. Run [Compare outcomes](check-drug-efficacy.md) for outcomes without models.
5. Run [Monitor model scores](monitor-credit.md) for deployed models.
6. Read [Report a result](../how-to/report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
