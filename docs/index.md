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

New users, devices, or conditions can change how a system behaves. That does not, by itself, mean people are worse off. Treat every alert as a failure and you chase normal variation; dismiss every alert and a real decline can go unchecked.

Use `samesame` to check a change against a concern you care about, or to compare a candidate model with the one in use on the same cases.

## Choose the question

Choose a test by the decision you need to make, not just because an alert fired.

--8<-- "snippets/test-choice-table.txt"

For more guidance on choosing, see [Choose a test](https://vathymut.github.io/samesame/explanation/test-choice/).

## Install

You need Python 3.12 or a later version.

```bash
python -m pip install samesame
# or
uv add samesame
```

## Try a first check

Suppose you want to check whether predicted risk tends to be higher in a new group. Here, `source` is the reference group and `target` is the group under review. Give each observation one numeric value—in this case, predicted risk. Higher means riskier. Make a holder, configure it, call it, then read `pvalue`. For real model scores, use predictions from cases the model did not train on. Record the seed and number of permutations if you need to repeat the run.

```python
import numpy as np
import samesame as ss

source = np.array([0.10, 0.22, 0.28, 0.35])
target = np.array([0.30, 0.42, 0.55, 0.61])

test = ss.MannWhitneyU(source, target)
test = test.set_permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
shift = test()
print(shift.pvalue, shift.statistic)
```

Expected output: `0.056 0.94`. The target scores tend to rank higher than the source scores. This is a score difference, not a result about whether outcomes got worse.

## Next steps

| Your task | Start here |
|---|---|
| Compare two groups of items | [Compare outcomes](https://vathymut.github.io/samesame/tutorials/check-drug-efficacy/) |
  | Watch the scores of a model in use | [Monitor model scores](https://vathymut.github.io/samesame/tutorials/monitor-credit/) |
| Compare two models on shared labels | [Compare models](https://vathymut.github.io/samesame/tutorials/compare-scorers/) |
| Compare groups with partial overlap | [Weight for common support](https://vathymut.github.io/samesame/how-to/weight-for-common-support/) |

## Further reading

- [Are you OK? Test for harmful (adverse) shift](https://vathymut.org/posts/2023-01-03-are-you-ok) and [In gentle praise of classifier tests](https://vathymut.org/posts/2022-01-22-in-gentle-praise-of-modern-tests) — two posts by the author.
- [Equivalence and Noninferiority Testing Using SAS/STAT Software](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf) — the case study behind the treatment example.
- Related R package: [`dsos`](https://cran.r-project.org/web/packages/dsos/) and its [10-minute crash course](https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html).

> **Why “samesame”?** The name comes from the expression “same, same … but different,” used in parts of the world for things that seem alike but are not identical. Score groups can look similar and still differ.
