<!-- markdownlint-disable MD041 MD033 -->
# samesame

<p align="center">
  <a href="https://pypi.org/project/samesame/"><img src="https://img.shields.io/pypi/v/samesame.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/samesame/"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python 3.12 and newer"></a>
  <a href="https://github.com/vathymut/samesame/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/astral-sh/ty"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json" alt="ty"></a>
  <a href="https://arxiv.org/abs/2107.02990"><img src="https://img.shields.io/badge/paper-UAI%202022-yellow" alt="UAI 2022 paper"></a>
</p>

> **Scores change. A change is not always bad.**
>
> `samesame` tests the scores of a model and flags harmful changes.
> It tells benign shift apart from harmful shift.

A score is one number for each item. `source` holds reference scores. `target` holds scores under review.

If you monitor a model, start with [Before you test](https://vathymut.github.io/samesame/get-started/before-you-test/). It defines orientation and the four holder steps. If you build on the API, see [API: Testing](https://vathymut.github.io/samesame/api/testing/) for contracts.

## What do you want to know?

| | Question | Test |
|---|---|---|
| 🔍 | Did the scores change? | `MannWhitneyU` |
| 🚨 | Did the scores move in a harmful direction? | `Dsos` |
| 🏆 | Is one model better than the other? | `DeLong` |
| 📊 | Do the two models differ at any point? | `Venkatraman` |

`DeLong` compares two AUROC values. `Venkatraman` compares two full ROC curves. Use `DeLong` to name the better scorer. Use `Venkatraman` to flag any shape difference.
Each test is a callable holder. Each call returns a frozen result with a p-value between 0 and 1.

## Install

You need Python 3.12 or a later version.

```bash
python -m pip install samesame
# or
uv add samesame
```

## Try it

A model assigns a risk score to each item. A high score means high risk.

1. Make holder with data.
2. Configure holder.
3. Call holder.
4. Read `pvalue`.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(seed=np.random.default_rng(12345))
shift = test()
print(shift.pvalue, shift.statistic)
```

Configuration returns a new holder. It keeps the old holder unchanged. Read [Before you test](https://vathymut.github.io/samesame/get-started/before-you-test/) for orientation and test choice.

## Cautions

- **Define the harmful direction first.** `Dsos` tests movement toward higher scores. Negate each score when lower values mark worse outcomes.
- **Use out-of-sample scores.** Derive each model score outside its training data. In-sample scores invalidate the p-value.
- **Read the p-value with caution.** A small p-value signals a change. A large p-value does not prove safety.
- **Check `.ess` for weighted results.** A small `.ess` reduces precision of the weighted p-value. Report `ESS/n` with each weighted p-value.

## Next steps

| Your task | Start here |
|---|---|
| Compare two groups of items | [Compare outcomes](https://vathymut.github.io/samesame/get-started/check-drug-efficacy/) |
| Watch the scores of a model in use | [Monitor model scores](https://vathymut.github.io/samesame/get-started/monitor-credit/) |
| Compare two scorers on shared labels | [Compare scorers](https://vathymut.github.io/samesame/get-started/compare-scorers/) |
| Compare groups with partial overlap | [Weight for common support](https://vathymut.github.io/samesame/examples/weight-for-common-support/) |
| See all tests and their inputs | [API: Testing](https://vathymut.github.io/samesame/api/testing/) · [API: Weighting](https://vathymut.github.io/samesame/api/weighting/) |

> **Why "samesame"?** In Southeast Asia, people say: *"same, same… but different."* Two groups of scores produce similar values and still differ. These tests locate that difference.
