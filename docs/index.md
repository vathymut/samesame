<!-- markdownlint-disable MD041 MD033 -->
# samesame

[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://pypi.org/project/samesame/)
[![Downloads](https://static.pepy.tech/badge/samesame)](https://pepy.tech/project/samesame)
[![UAI 2022](https://img.shields.io/badge/paper-UAI%202022-yellow)](https://arxiv.org/abs/2107.02990)

> *Same, same but different...* — did it change, and did it get worse?

Choose **one score you care about** for each observation: risk, error,
confidence, an outlier score, or the outcome itself. Compare **source**, the
reference sample (often training data or a past deployment), with **target**,
the sample under review (often the current deployment). While labels are
delayed, score with a model. Once outcomes arrive, score with the outcome
itself.

Two questions, two tests:

- **Did the scores shift?** `ss.test_shift` — a two-sided ROC AUC test
  of whether target scores tend to rank above or below source scores. It is
  not an omnibus test: some shape changes leave this ranking pattern unchanged.
- **Did it get worse?** `ss.test_harm(..., worse="higher")` — a focused
  one-sided test toward the tail you declare harmful *before testing*.

## Installation

```bash
python -m pip install samesame
```

Requires Python 3.12+, `numpy`, `scipy`, `scikit-learn`.

## Quickstart in 30s

```python
import numpy as np
import samesame as ss

rng = np.random.default_rng(12345)
source_scores = rng.normal(loc=0.0, scale=1.0, size=600)
target_scores = rng.normal(loc=0.6, scale=1.0, size=600)

shift = ss.test_shift(source=source_scores, target=target_scores, rng=rng)
harm = ss.test_harm(source=source_scores, target=target_scores, worse="higher", rng=rng)

print(f"Shift p-value: {shift.pvalue:.4f}")  # → 0.0002
print(f"Harm  p-value: {harm.pvalue:.4f}")   # → 0.0001
```

Both p-values are small. Target moved up, and up is the direction you marked
harmful before testing — so the shift test flags rank separation, and the
harm test flags movement toward that harmful tail.

> Pick the score from its meaning, not from p-values. If a fitted model
> produced it, score each row out of sample.

## Where next

- [Get started in 5 min](https://vathymut.github.io/samesame/examples/tutorials/get-started/)
- [Is the new drug good enough?](https://vathymut.github.io/samesame/examples/trials/check-drug-efficacy/) — harm test, no model, n=70
- [Monitor a credit model](https://vathymut.github.io/samesame/examples/credit/monitor-credit/) + [common-support weighting](https://vathymut.github.io/samesame/examples/credit/weight-for-common-support/)
- [Benign vs harmful shift](https://vathymut.github.io/samesame/explanation/benign-vs-harmful-shift/) · [How the harm test works](https://vathymut.github.io/samesame/explanation/harmful-shift-statistic/) · [API reference](https://vathymut.github.io/samesame/api/testing/)
