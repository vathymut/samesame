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

`samesame` provides statistical tests for comparing score groups, checking a score for adverse shift, and comparing models on the same cases. A score change does not, by itself, show that people are worse off.

## Install

You need Python 3.12 or later.

```bash
python -m pip install samesame
# or
uv add samesame
```

## Quick example

`candidate` is the group under review; `reference` is the baseline. This example checks whether predicted-risk scores tend to rank higher in the candidate group. It is a score comparison, not a test of whether outcomes got worse.

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

test = ss.MannWhitneyU(candidate, reference)
shift = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(shift.pvalue, shift.statistic)
```

Expected output: `0.056 0.9375`. The candidate scores tend to rank higher in this example.

For versions and reproducibility, see [API: Testing](reference/testing.md#reproducibility).

## Choose the question

Choose a test by the decision you need to make, not just because an alert fired.

--8<-- "snippets/test-choice-table.txt"

For more guidance, see [Choose a test](explanation/test-choice.md).

## Next steps

| Your task | Start here |
|---|---|
| Compare two groups of items | [Compare outcomes](tutorials/check-drug-efficacy.md) |
| Watch the scores of a model in use | [Monitor model scores](tutorials/monitor-credit.md) |
| Compare two models on shared labels | [Compare models](tutorials/compare-scorers.md) |
| Compare groups with partial overlap | [Weight for common support](how-to/weight-for-common-support.md) |

## Further reading

- [Are you OK? Test for harmful (adverse) shift](https://vathymut.org/posts/2023-01-03-are-you-ok) and [In gentle praise of classifier tests](https://vathymut.org/posts/2022-01-22-in-gentle-praise-of-modern-tests) — two posts by the author.
- [Equivalence and Noninferiority Testing Using SAS/STAT Software](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf) — the case study behind the treatment example.
- Related R package: [`dsos`](https://cran.r-project.org/web/packages/dsos/) and its [10-minute crash course](https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html).
- Paired ROC comparisons: R [`pROC`](https://rdrr.io/cran/pROC/man/roc.test.html) implements the DeLong and Venkatraman tests, and Stata `roccomp` implements DeLong. See [Terminology](reference/terminology.md) for the names used in other software.

> **Why “samesame”?** The name comes from the expression “same, same … but different,” used in parts of the world for things that seem alike but are not identical. Score groups can look similar and still differ.
