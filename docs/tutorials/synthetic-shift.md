# Tutorial: Test synthetic shift

**Purpose:** run a fast offline check without HELOC data.
**You need:** Python 3.12 or later, `numpy`, and `samesame`.
**You learn:** generate `source` and `target`, run shift and harm tests, read p-values.
**Prerequisites:** read [Before you test](before-you-test.md) first. It defines orientation and the four holder steps.

No HELOC data? No problem. This check uses `numpy` only and runs in under one second. No download, no waiting.

## 1. Generate data

Higher values mark more harm here.

```python
import numpy as np

rng = np.random.default_rng(12345)
source = rng.normal(0.0, 1.0, 500)
target = rng.normal(0.5, 1.0, 500)
```

`source` holds 500 reference scores and `target` holds 500 scores under review. The mean shifts by 0.5. That shift is large enough to see, small enough to need a test.

## 2. Screen for shift

Make holder, configure holder, call holder, read `pvalue`. The words change. The rhythm stays.

```python
import samesame as ss

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: p-value `0.0002` and AUROC `0.65`. The result supplies strong evidence of shift, not proof of harm.

## 3. Test for harm

Higher scores mark more harm. Pass scores as-is.

```python
test = ss.Dsos(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
harm = test()
print(harm.pvalue, harm.statistic)
```

Expected output: p-value `0.0001`. The shift moves toward the harmful tail. That pattern is what `Dsos` catches.

## 4. Read the results

- **Shift screen:** `MannWhitneyU` asks whether target-over-source AUROC differs from 0.5.
- **Harm test:** `Dsos` asks whether `target` moved into the high-score tail.
- **No labels needed:** both tests use scores only. You can run them before labels arrive.

**Recap:** you generated synthetic scores and ran shift and harm tests with the same four holder steps. You validated the workflow offline. Real data is next.

## Next steps

1. Read [Choose a test](../explanation/test-choice.md). It matches the test to the question.
2. Run [Compare outcomes](check-drug-efficacy.md) for outcomes without models.
3. Run [Monitor model scores](monitor-credit.md) for deployed models.
4. Read [Report a result](../how-to/report-a-result.md). It records seed and counts.

--8<-- "snippets/abbreviations.txt"
