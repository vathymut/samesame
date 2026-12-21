<!-- markdownlint-disable MD041 MD033 -->
# samesame

<p align="center">
  <a href="https://pypi.org/project/samesame/"><img src="https://img.shields.io/pypi/v/samesame.svg" alt="PyPI version"></a>
  <a href="https://pepy.tech/project/samesame"><img src="https://img.shields.io/pepy/dt/samesame.svg" alt="Total PyPI downloads"></a>
  <a href="https://pypi.org/project/samesame/"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python 3.12 and newer"></a>
  <a href="https://github.com/vathymut/samesame/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT license"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/astral-sh/ty"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json" alt="ty"></a>
  <a href="https://arxiv.org/abs/2107.02990"><img src="https://img.shields.io/badge/paper-UAI%202022-yellow" alt="UAI 2022 paper"></a>
</p>

<p class="ss-hero">Scores shift in production. Most shifts are harmless.</p>

`samesame` provides statistical tests for comparing score groups, testing a
score for adverse shift, comparing two models on the same cases, and checking a
predicted cumulative incidence curve against observed competing-risks data.

A score change does not, by itself, show that people are worse off. These tests
help you ask the narrower question behind a decision.

## Install

You need Python 3.12 or later.

```bash
python -m pip install samesame
# or
uv add samesame
```

## Quick example

`candidate` is the group under review. `reference` is the baseline. This example
checks whether `candidate` scores tend to rank higher than `reference` scores.

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

shift = ss.rank_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"{shift.pvalue:.3f} {shift.statistic:.4f}")
```

```text
0.056 0.9375
```

`statistic` is AUROC, with `candidate` labeled 1. A value of 0.5 means neither
group tends to rank above the other. A value of 1.0 means every `candidate`
score outranks every `reference` score.

## Start here

<p class="ss-cta">
  <a class="md-button md-button--primary" href="https://vathymut.github.io/samesame/tutorials/prosper-credit-case-study/">Run the tutorial</a>
  <a class="md-button" href="https://vathymut.github.io/samesame/guides/choose-a-test/">Choose a test</a>
</p>

The tutorial uses the tests on one portfolio, from new loan scores to default
forecasts. The guide routes from your data and decision to one test.
[Reference](https://vathymut.github.io/samesame/reference/) defines shared terms
and result fields. The
[API reference](https://vathymut.github.io/samesame/reference/api/) holds exact
inputs and options.

## Further reading

- [Are you OK? Test for harmful (adverse) shift](https://vathymut.org/posts/2023-01-03-are-you-ok) and [In gentle praise of classifier tests](https://vathymut.org/posts/2022-01-22-in-gentle-praise-of-modern-tests) — two posts by the author.
- [Equivalence and Noninferiority Testing Using SAS/STAT Software](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf) — the case study behind the treatment example.
- Related R package: [`dsos`](https://cran.r-project.org/web/packages/dsos/) and its [10-minute crash course](https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html).
- Rank tests in other packages: SciPy [`mannwhitneyu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html) and Julia [`HypothesisTests.jl`](https://juliastats.org/HypothesisTests.jl/stable/nonparametric/#Mann-Whitney-U-test).
- Paired ROC comparisons: R [`pROC`](https://rdrr.io/cran/pROC/man/roc.test.html) implements the DeLong and Venkatraman tests, and Stata `roccomp` implements DeLong. See [Reference](https://vathymut.github.io/samesame/reference/#terms) for the shared terms.

## Why “samesame”?

The name comes from the expression “same, same … but different,” used in parts
of the world for things that seem alike but are not identical. Score groups can
look similar and still differ.
