# `MannWhitneyU`

Use `MannWhitneyU` to compare rank separation between two groups. Its statistic is the area under the receiver operating characteristic curve (AUROC): the probability that a `candidate` value ranks above a `reference` value, with ties counting as half.

The two-sided permutation test assumes that group labels are exchangeable for the pooled scores. Its p-value tests that null, not only whether the rank probability is `0.5` when the distributions otherwise differ.

| | |
|---|---|
| Question | Is the observed rank separation unusual under exchangeable group labels? |
| Inputs | `candidate` values under review; `reference` baseline values |
| Run | `.permutation(seed=..., n_permutations=..., batch=...)` |
| `statistic` | AUROC, with `candidate` labeled 1 and `reference` labeled 0 |
| `alternative` | `two-sided` |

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

Expected output: `0.056 0.9375`. Candidate values usually rank higher in these eight observations.

## Null and statistic

The test labels `candidate` as 1 and `reference` as 0. The AUROC equals the Mann–Whitney U statistic divided by the product of the two group sizes. A value of `0.5` means that neither group tends to rank above the other.

--8<-- "snippets/two-sample-permutation-null.txt"

An AUROC above `0.5` means candidate values tend to rank higher; below `0.5` means reference values tend to rank higher. The two-sided alternative counts results in either direction as extreme.

## What this does not establish

A rejection is evidence against label exchangeability. It is not proof of a location shift, a median difference, or equal distributions, and it does not detect every distributional difference.

Other packages use different nulls. SciPy and Stata describe equal distributions, R `stats` describes a location shift, and R `coin` describes a zero median difference. Those descriptions agree only under extra assumptions.

A high AUROC is not evidence of harm, better outcomes, or a causal effect. The test does not estimate a decision threshold.

## Edge cases

- Ties use tie-group masses with 0.5 weight. This is the same convention as average ranks (midranks) in other packages. No jitter is needed.
- This test runs permutation inference only. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` for asymptotic inference.

## Weighting

Use overlap weights for common support. See [API: Weighting](weighting.md) for the formula, `Weights.from_probabilities`, `Weights`, and `weights.ess`. Pass `weights` to the constructor. Start unweighted; add weights for a defined overlap question.

## Also known as

- Mann–Whitney U test
- Wilcoxon rank-sum test
- Mann–Whitney–Wilcoxon (MWW) test
- Wilcoxon–Mann–Whitney (WMW) test

The statistic has several names: probabilistic index, probability of superiority, common-language effect size, and AUROC. The symbol differs by package: `U` in SciPy and Julia; `W` in R and `rstatix`; `T` in Stata.

## Other implementations

- Python [`scipy.stats.mannwhitneyu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html) supports exact, asymptotic, and permutation inference and returns `U`.
- R [`stats::wilcox.test`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/wilcox.test.html) supports exact and normal-approximation inference and returns `W`. [`coin::wilcox_test`](https://rdrr.io/cran/coin/man/LocationTests.html) uses conditional inference with midranks.
- Stata [`ranksum`](https://www.stata.com/manuals/rranksum.pdf) reports the rank sum `T` and `z`, and `porder` reports the probability of superiority.
- Julia [`HypothesisTests.MannWhitneyUTest`](https://juliastats.org/HypothesisTests.jl/stable/nonparametric/#Mann-Whitney-U-test) returns `U` and selects exact or approximate inference from the sample sizes and ties.

## Reference

Mann, H. B., and Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18(1), 50–60.

::: samesame.MannWhitneyU
    options:
      show_root_heading: true
      heading_level: 3
      inherited_members: [statistic]

## Next steps

- Use [Choose a test](../explanation/test-choice.md) to compare it with the other tests.
- Follow the [Quickstart](../tutorials/quickstart.md).
- See [Terminology](terminology.md) for the names used in other software.
- See [API: Testing](testing.md) for reproducibility settings.
