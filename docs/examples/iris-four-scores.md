# Four scores, two splits: the iris lesson

> The iris example comes from Kamulete (2022), *Test for non-negligible adverse
> shifts* (UAI). Plots, splits, and score definitions are in the R vignette
> [A 10-minute Crash Course](https://vathymut.github.io/dsos/articles/motivation.html).

Two source-target splits, read through four scores. All four scores
point higher-is-worse; for domain probability that means "more
target-like," not harmful on its own.

## The setup

The iris data split two ways: by random sampling, and by keeping only the
densest region as an in-distribution test set. Each split is judged with
four scores:

- domain-classifier probability, for source-target separation;
- density-based outlier score from an isolation forest;
- residual error from out-of-bag random-forest predictions; and
- prediction uncertainty, the standard error of the mean prediction.

The domain score tracks group separation. The other three track
possible harm. Results use `s = −log2(p)`. An `s` of `k` means `p = 2⁻ᵏ` —
like `k` heads in a row from a fair coin.

## Finding 1: a shift flag can be benign

Under random sampling, the test on the domain-classifier score rejects
sharply (`s ≈ 8`), while tests on residual, density, and
prediction-uncertainty scores stay compatible with no adverse shift. A shift
flag says the groups differ; it does not say the difference harms.

## Finding 2: dense points are not automatically safe

Under the in-distribution split, density-based detection stays quiet — the
points look familiar — yet residual-error and prediction-uncertainty tests
reject the null of no adverse shift. The densest region overlaps the
`versicolor`/`virginica` boundary, where the classifier struggles to
tell the classes apart.
Dense points are not automatically safe; watching only for outliers
misses them.

## Takeaway for `samesame`

`test_shift` detects rank-based score separation, not harm.
The random-split flag and the quiet density test on hard inliers show why no
single score sees the whole shift. Choose a score tied to the harm you care
about and declare `worse` before testing. Then run `test_shift` for rank
separation separately from `test_harm` for movement toward the harmful tail.
