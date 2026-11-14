<!-- markdownlint-disable MD041 MD033 -->
# samesame

[![PyPI](https://img.shields.io/pypi/v/samesame.svg)](https://pypi.org/project/samesame/)
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://pypi.org/project/samesame/)
[![Downloads](https://static.pepy.tech/badge/samesame)](https://pepy.tech/project/samesame)
[![UAI 2022](https://img.shields.io/badge/paper-UAI%202022-yellow)](https://arxiv.org/abs/2107.02990)

> *Same, same but different...* — did it change, and did it get worse?

A small p-value alone is not a reason to retrain. With large samples, even
trivial score differences can produce small p-values, leading to false alarms.
`samesame` separates two questions: did the scores shift, and did the target
move toward values you defined in advance as harmful?

Choose one score per observation — risk, error, confidence, an outlier score,
or the outcome itself. Compare `source`, the reference sample (often training
data or an earlier deployment), with `target`, the sample under review (often
the current deployment). Both are permutation tests: they shuffle group labels
while holding scores fixed, so produce any model-based scores out of sample or
out of fold.

## Installation

```bash
pip install samesame
# or with uv:
uv add samesame
```

Requires Python 3.12+, `numpy`, `scipy`, `scikit-learn`.

## Try it

Compare a reference `source_risk` distribution (higher values = worse risk)
against two deployment scenarios — a benign shift where risk drops, and a
harmful shift where risk rises:

```python
import numpy as np
import samesame as ss

rng = np.random.default_rng(12345)
source_risk = rng.normal(loc=0.25, scale=0.07, size=400)
benign_target = rng.normal(loc=0.20, scale=0.07, size=400)   # risk decreased
harmful_target = rng.normal(loc=0.30, scale=0.07, size=400)  # risk increased

# Benign shift: scores shifted, but did not move into the high-risk tail
print(f"Benign  shift p: {ss.shift_pvalue(source=source_risk, target=benign_target, rng=rng):.4f}")  # → 0.0002
print(f"Benign  harm  p: {ss.harm_pvalue(source=source_risk, target=benign_target, rng=rng):.4f}")   # → 1.0000

# Harmful shift: scores shifted and moved toward higher risk
print(f"Harmful shift p: {ss.shift_pvalue(source=source_risk, target=harmful_target, rng=rng):.4f}")  # → 0.0002
print(f"Harmful harm  p: {ss.harm_pvalue(source=source_risk, target=harmful_target, rng=rng):.4f}")   # → 0.0001
```

Every score above treats higher values as worse. When lower values mean more
harm — confidence, for instance — negate the scores before calling
`harm_pvalue`.

## Where next

- [Get started in 5 min](https://vathymut.github.io/samesame/examples/tutorials/get-started/)
- [Is the new drug good enough?](https://vathymut.github.io/samesame/examples/trials/check-drug-efficacy/) — harm test, no model, n=70
- [Monitor a credit model](https://vathymut.github.io/samesame/examples/credit/monitor-credit/) + [common-support weighting](https://vathymut.github.io/samesame/examples/credit/weight-for-common-support/)
- [Four scores, two splits (the iris lesson)](https://vathymut.github.io/samesame/examples/iris-four-scores/) · [Benign vs harmful shift](https://vathymut.github.io/samesame/explanation/benign-vs-harmful-shift/) · [Common-support weighting](https://vathymut.github.io/samesame/explanation/common-support-weighting/) · [How the harm test works](https://vathymut.github.io/samesame/explanation/harmful-shift-statistic/) · [API reference: testing](https://vathymut.github.io/samesame/api/testing/) and [weighting](https://vathymut.github.io/samesame/api/weighting/)
