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

Use a test of equal distributions when any change matters. Use these tests when you need a decision: is the `candidate` group worse off, or does one model rank cases better? The narrower question avoids false alarms from harmless change.

## Install

You need Python 3.12 or later.

```bash
python -m pip install samesame
# or
uv add samesame
```

## Quick example

`candidate` is the group under review; `reference` is the baseline. This example checks whether predicted-risk scores tend to rank higher in the candidate group.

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

For versions and reproducibility, see [API: Testing](https://vathymut.github.io/samesame/reference/testing/#reproducibility).

## Choose the question

Choose a test by the decision you need to make, not just because an alert fired.

<!-- Inline: this page is also the PyPI README, and PyPI does not expand
     MkDocs snippets. Keep the table in sync with
     snippets/test-choice-table.txt. -->

| Test | Use it to ask |
|---|---|
| `MannWhitneyU` | Do values in the candidate group tend to rank higher or lower than values in the reference group? |
| `Dsos` | Did a score move toward the high end you chose as harmful? |
| `DeLong` | On the same cases, does the candidate rank outcomes better than the reference model? |
| `Venkatraman` | On the same cases, do the models make different trade-offs between catching cases and false alarms? |

For more guidance, see [Choose a test](https://vathymut.github.io/samesame/explanation/test-choice/).

## Next steps

<!-- This page is also the PyPI and GitHub README. Use absolute site URLs
     so the links work off the MkDocs site. -->

| Your task | Start here |
|---|---|
| Compare two groups of items | [Compare outcomes](https://vathymut.github.io/samesame/tutorials/check-drug-efficacy/) |
| Watch the scores of a model in use | [Monitor model scores](https://vathymut.github.io/samesame/tutorials/monitor-credit/) |
| Compare two models on shared labels | [Compare models](https://vathymut.github.io/samesame/tutorials/compare-scorers/) |
| Compare groups with partial overlap | [Weight for common support](https://vathymut.github.io/samesame/tutorials/weight-for-common-support/) |
| Test groups after weighting | [Test with overlap weights](https://vathymut.github.io/samesame/tutorials/test-with-overlap-weights/) |

## Scope

- The package compares two samples or two models. It does not compare more than two models in one call.
- `MannWhitneyU`, `Dsos`, and `Venkatraman` use permutation inference. `DeLong` also offers an asymptotic test.
- The package does not implement partial AUC, smoothed ROC curves, or causal inference. It does not identify the feature that caused a shift.

## How to cite

If you use `samesame` in a report or paper, cite the package and the D-SOS paper:

Kamulete, V. M. (2022). Test for non-negligible adverse shifts. *Proceedings of the 38th Conference on Uncertainty in Artificial Intelligence*, PMLR 180:959–968.

The [citation metadata](https://github.com/vathymut/samesame/blob/main/CITATION.cff) gives the software entry.

## Further reading

- [Are you OK? Test for harmful (adverse) shift](https://vathymut.org/posts/2023-01-03-are-you-ok) and [In gentle praise of classifier tests](https://vathymut.org/posts/2022-01-22-in-gentle-praise-of-modern-tests) — two posts by the author.
- [Equivalence and Noninferiority Testing Using SAS/STAT Software](https://support.sas.com/resources/papers/proceedings15/SAS1911-2015.pdf) — the case study behind the treatment example.
- Related R package: [`dsos`](https://cran.r-project.org/web/packages/dsos/) and its [10-minute crash course](https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html).
- Rank tests in other packages: SciPy [`mannwhitneyu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html) and Julia [`HypothesisTests.jl`](https://juliastats.org/HypothesisTests.jl/stable/nonparametric/#Mann-Whitney-U-test).
- Paired ROC comparisons: R [`pROC`](https://rdrr.io/cran/pROC/man/roc.test.html) implements the DeLong and Venkatraman tests, and Stata `roccomp` implements DeLong. See [API: Testing](https://vathymut.github.io/samesame/reference/testing/#terms) for the shared terms.

> **Why “samesame”?** The name comes from the expression “same, same … but different,” used in parts of the world for things that seem alike but are not identical. Score groups can look similar and still differ.
