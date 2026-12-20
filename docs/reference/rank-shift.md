# `rank_shift`

Two groups. One merged pile of scores. Shuffle the group labels and deal the pile back out. Does the real deal look unusual? That is the whole plot of `rank_shift`.

Use `rank_shift` to compare rank separation between two groups. The test is the AUROC form of the Mann–Whitney U test. Its statistic is the area under the receiver operating characteristic curve (AUROC): the probability that a `candidate` value ranks above a `reference` value, with ties counting as half.

The permutation test assumes that group labels are exchangeable for the pooled scores. Its p-value tests that null. It does not test only whether the rank probability is `0.5` when the distributions otherwise differ.

| | |
|---|---|
| Question | Is the observed rank separation unusual under exchangeable group labels? |
| Inputs | `candidate` values under review; `reference` baseline values |
| Run | `rank_shift(candidate, reference, ...)` |
| `statistic` | AUROC, with `candidate` labeled 1 and `reference` labeled 0 |
| `test_id` | `rank_shift` |
| `method` | `permutation` |
| `alternative` | `two-sided` (default), `greater`, or `less` |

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
print(shift.pvalue, shift.statistic)
```

Expected output: `0.056 0.9375`. Candidate values usually rank higher in these eight observations.

`shift.statistic` is the observed AUROC.

## Null and statistic

The null is the shuffled deal: group labels carry no information, so any split of the pooled scores into groups of these sizes is equally likely. The test labels `candidate` as 1 and `reference` as 0. For unweighted samples, the AUROC equals the Mann–Whitney U statistic divided by the product of the two group sizes. With `overlap_weights=`, the statistic is a weighted AUROC with the same `candidate`/`reference` and tie conventions, so it does not generally equal the unweighted U divided by the product of the two group sizes. A value of `0.5` means that neither group tends to rank above the other.

Under the null, the pooled observations are exchangeable: every assignment of group labels with the same group sizes is equally likely. This is stronger than a null that only says `P(candidate > reference) = 0.5`. Julia's `HypothesisTests.jl` makes the same point: equality of the distributions is what makes the exact test valid, and the weaker probability statement is not enough.

--8<-- "snippets/two-sample-permutation-null.txt"

An AUROC above `0.5` means candidate values tend to rank higher; below `0.5` means reference values tend to rank higher. The default two-sided alternative counts results in either direction as extreme; `greater` tests higher candidate ranks and `less` tests lower candidate ranks. A small p-value is evidence against label exchangeability; the AUROC reports the direction and size of the ordering difference.

SciPy and Stata describe the null as equal distributions, R `stats` describes a location shift, and R `coin` describes a zero median difference. These descriptions agree only under extra assumptions.

## Edge cases

- `candidate` and `reference` must be non-empty 1-D arrays of finite numbers. `overlap_weights`, when supplied, must be an `OverlapWeights` object whose `candidate` and `reference` arrays match the sample lengths.
- Ties use tie-group masses with 0.5 weight. This is the same convention as average ranks (midranks) in other packages. No jitter is needed.
- This test runs permutation inference only. Use `scipy.stats.mannwhitneyu(..., method="asymptotic")` for asymptotic inference.

## Weighting

Use overlap weights for common support. See [API: Weighting](weighting.md) for the formula, `OverlapWeights.from_probs`, `OverlapWeights`, and `weights.ess`. Pass `overlap_weights=` to `rank_shift`. Start unweighted; add weights for a defined overlap question.

With `overlap_weights=`, each value contributes in proportion to its mean-normalized weight. The statistic stays between `0` and `1` and still counts ties as half, but it is a weighted AUROC, not ordinary U divided by the group sizes.

## Also known as

- Mann–Whitney U test
- Wilcoxon rank-sum test
- Mann–Whitney–Wilcoxon (MWW) test
- Wilcoxon–Mann–Whitney (WMW) test

The statistic has several names: probabilistic index, probability of superiority, common-language effect size, and AUROC. The symbol differs by package: `U` in SciPy and Julia; `W` in R and `rstatix`; `T` in Stata.

## Other implementations

- Python [`scipy.stats.mannwhitneyu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html) supports exact, asymptotic, and permutation inference and returns `U`. Its `method="auto"` uses the exact test when one sample has at most 8 values and there are no ties. The exact test does not correct for ties; SciPy recommends a permutation test for small tied samples.
- R [`stats::wilcox.test`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/wilcox.test.html) supports exact and normal-approximation inference and returns `W`. [`coin::wilcox_test`](https://rdrr.io/cran/coin/man/LocationTests.html) uses conditional inference with midranks.
- Stata [`ranksum`](https://www.stata.com/manuals/rranksum.pdf) reports the rank sum `T` and `z`, and `porder` reports the probability of superiority.
- Julia [`HypothesisTests.MannWhitneyUTest`](https://juliastats.org/HypothesisTests.jl/stable/nonparametric/#Mann-Whitney-U-test) returns `U` and selects exact or approximate inference from the sample sizes and ties.

This package always uses permutation inference and handles ties with midranks. That makes it a useful check when another package's exact test ignores ties.

## Reference

Mann, H. B., and Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18(1), 50–60.

::: samesame.rank_shift
    options:
      show_root_heading: true
      heading_level: 3

## Next steps

- Use [Choose a test](../explanation/test-choice.md) to compare it with the other tests.
- Follow the [Quickstart](../tutorials/quickstart.md).
- See [API: Testing](testing.md) for reproducibility settings.
