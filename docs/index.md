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

> **Scores shift in production. Most shifts are harmless.**
>
> Did it shift? Did it get worse?
>
> `samesame` separates harmful shifts from benign ones.

A score is one number for each item. Think of `source` as your reference sample (often training data or a past deployment) and `target` as the sample under review (often the current deployment). You ask two questions: did it shift, and did it get worse?

Large samples turn trivial shifts into small p-values. `samesame` separates the shift screen from the harm test so you act only when harm shows.

If you watch a model in production, start with [Before you test](https://vathymut.github.io/samesame/tutorials/before-you-test/). It defines orientation and the four holder steps. If you hold a score and need the right null, read [Choose a test](https://vathymut.github.io/samesame/explanation/test-choice/).

## What do you want to know?

--8<-- "snippets/test-choice-table.txt"

`DeLong` compares two models by rank. `Venkatraman` compares two full ROC curves. Each test is a callable holder that returns a frozen result. Match your question to the right guide.

## Install

You need Python 3.12 or a later version.

```bash
python -m pip install samesame
# or
uv add samesame
```

## Try it

Here higher means riskier. Walk four steps: make, configure, call, read `pvalue`. Record the seed so a reviewer can rerun your test. See [Report a result](https://vathymut.github.io/samesame/how-to/report-a-result/) for fields and [Before you test](https://vathymut.github.io/samesame/tutorials/before-you-test/) for orientation and out-of-sample rules.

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

Two arrays, four steps, one p-value you can defend.

## Next steps

| Your task | Start here |
|---|---|
| Compare two groups of items | [Compare outcomes](https://vathymut.github.io/samesame/tutorials/check-drug-efficacy/) |
| Watch the scores of a model in use | [Monitor model scores](https://vathymut.github.io/samesame/tutorials/monitor-credit/) |
| Compare two models on shared labels | [Compare models](https://vathymut.github.io/samesame/tutorials/compare-scorers/) |
| Compare groups with partial overlap | [Weight for common support](https://vathymut.github.io/samesame/how-to/weight-for-common-support/) |
| See all tests and their inputs | [API: Testing](https://vathymut.github.io/samesame/reference/testing/) · [API: Weighting](https://vathymut.github.io/samesame/reference/weighting/) |

--8<-- "snippets/abbreviations.txt"
