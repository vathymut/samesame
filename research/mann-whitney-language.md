# How established packages document the Mann–Whitney U / Wilcoxon rank-sum test

Research brief for `samesame` docstrings and docs pages, focused on terminology and
explanatory language. Compiled 2026-12-03. All quotes are verbatim from the source named
next to them.

Scope note: every claim below is traceable to a URL in this file. I used official
documentation, package help pages, and package source. Where a package does not document
something, I say so. Quotes from PDFs preserve the wording but may normalize spacing in
mathematical notation. Section 12 lists gaps and traps.

---

## 1. Short answer

The sources fall into four documented framings of the null hypothesis. The framing is not
cosmetic: it changes what the test is said to estimate.

| Framing | Packages | Typical wording |
| --- | --- | --- |
| Equality of distributions, with stochastic-ordering alternatives | SciPy, Stata, Julia | "the distribution underlying sample x is the same as the distribution underlying sample y" |
| Location shift | R `stats`, `coin` (also), Julia (as a model) | "differ by a location shift of mu" |
| Median difference | `coin` (explicit null), Stata `signrank` (related) | "mu = Y1 - Y2 and Ys is the median of the responses" |
| Probabilistic index / probability of superiority | `statsmodels`, Stata `porder`, Julia (as a warning) | "p = P(x1 > x2) + 0.5 * P(x1 = x2)" |

Only `statsmodels` and Julia state the interpretation trap in strong terms. Only Julia
states that the test is **not** a test of `P(x > y) = P(y > x)` alone. R states the
median trap for its confidence interval, not for the test.

| Source | Version checked | Entry point | Statistic name |
| --- | --- | --- | --- |
| SciPy | 1.18.0 | `scipy.stats.mannwhitneyu` | `U` |
| statsmodels | 0.15.0 | `statsmodels.stats.nonparametric.rank_compare_2indep` (no MW function) | Brunner–Munzel `W`; `prob1` |
| R `stats` | 4.6.0 (R-devel manual) | `stats::wilcox.test` | `W` (rank sum, minimum subtracted) |
| `coin` | 1.4-6 | `coin::wilcox_test` | linear statistic; `statistic()` |
| `rstatix` | 1.1.0 | `rstatix::wilcox_test` | `statistic` = rank-sum `W` |
| Stata | current manual (r19 examples) | `ranksum` | `T` (rank sum), `z`; `porder` |
| Julia `HypothesisTests.jl` | 0.12.3 | `MannWhitneyUTest` | `U` |

`statsmodels` has **no** Mann–Whitney U function. The API list for
`statsmodels.stats.nonparametric` includes `rank_compare_2indep` and
`rank_compare_2ordinal`; the former is a Brunner–Munzel-based test of a probabilistic
index. It is included because its documentation contains the clearest warning about median
interpretation, and because it supplies the "probability of superiority" vocabulary.

---

## 2. Python: `scipy.stats.mannwhitneyu`

Docs: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html>
(version 1.18.0).
Source: <https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_mannwhitneyu.py#L236-L537>.

### 2.1 Null and alternative

Opening definition:

> "Perform the Mann-Whitney U rank test on two independent samples."
>
> "The Mann-Whitney U test is a nonparametric test of the null hypothesis that the
> distribution underlying sample x is the same as the distribution underlying sample y. It
> is often used as a test of difference in location between distributions."

The alternatives are written in survival-function form:

> "Let SX(u) and SY(u) be the survival functions of the distributions underlying x and y,
> respectively."

> "'two-sided': the distributions are not equal, i.e. SX(u) ≠ SY(u) for at least one u."

> "'less': the distribution underlying x is stochastically less than the distribution
> underlying y, i.e. SX(u) < SY(u) for all u."

> "'greater': the distribution underlying x is stochastically greater than the distribution
> underlying y, i.e. SX(u) > SY(u) for all u."

Then the location caveat:

> "Under a more restrictive set of assumptions, the alternative hypotheses can be expressed
> in terms of the locations of the distributions; see [5] section 5.1."

Reference [5] is Fay and Proschan (2010), "Wilcoxon-Mann-Whitney or t-test? On assumptions
for hypothesis tests and multiple interpretations of decision rules."

The word "median" does **not** appear anywhere on the SciPy page (I checked the rendered
page: zero matches). The page also never uses "shift" in its own prose; "location" is the
only location-family word. It uses "rank test" in the opening sentence and "Wilcoxon rank
sum test" once in the Notes.

### 2.2 Ties, continuity, exact vs asymptotic, sample size

> "use_continuity : bool, optional — Whether a continuity correction (1/2) should be
> applied. Default is True when method is 'asymptotic'; has no effect otherwise."

> "'asymptotic': compares the standardized test statistic against the normal distribution,
> correcting for ties."

> "'exact': computes the exact p-value by comparing the observed U statistic against the
> exact distribution of the U statistic under the null hypothesis. No correction is made
> for ties."

> "'auto': chooses 'exact' when the size of one of the samples is less than or equal to 8
> and there are no ties; chooses 'asymptotic' otherwise."

> "method 'exact' is recommended when there are no ties and when either sample size is less
> than 8 [1]."

> "Note that the exact method is not corrected for ties, but mannwhitneyu will not raise
> errors or warnings if there are ties in the data. If there are ties and either samples is
> small (fewer than ~10 observations), consider passing an instance of PermutationMethod as
> the method to perform a permutation test."

The worked example explains the continuity correction in plain language:

> "mannwhitneyu reduces the distance between the test statistic and the mean μ = nx ny / 2
> by 0.5 to correct for the fact that the discrete statistic is being compared against a
> continuous distribution."

This is a useful, quotable explanation of *why* the correction exists, not just that it
does.

### 2.3 The statistic

> "statistic : float — The Mann-Whitney U statistic corresponding with sample x. See Notes
> for the test statistic corresponding with sample y."

> "pvalue : float — The associated p-value for the chosen alternative."

> "zstatistic : array_like — When method = 'approx', this is the normalized z-statistic:
> z = (U - mn - d) / se"

(Note the documentation inconsistency: the parameter values are `'asymptotic'`, but the
`zstatistic` entry says `method = 'approx'`.)

Notes on the relation to the rank sum:

> "If U1 is the statistic corresponding with sample x, then the statistic corresponding
> with sample y is U2 = x.shape[axis] * y.shape[axis] - U1."

> "The p-value and standardized z-statistic produced by the Mann-Whitney U test is identical
> to that produced by a Wilcoxon rank sum test, but different raw statistics are associated
> with the tests. Specifically, the rank sum statistic corresponding with the first sample
> is R1 = U1 + x.shape[axis] * (x.shape[axis] + 1) / 2."

### 2.4 What it does not test

SciPy gives no standalone warning paragraph. The only guard is the sentence "It is often
used as a test of difference in location between distributions" followed much later by
"Under a more restrictive set of assumptions...". It does **not** say "not a test of equal
medians". It does describe itself as a substitute for the t-test:

> "The Mann-Whitney U test is a non-parametric version of the t-test for independent
> samples. When the means of samples from the populations are normally distributed,
> consider scipy.stats.ttest_ind."

### 2.5 Names

```python
scipy.stats.mannwhitneyu(x, y, use_continuity=True, alternative='two-sided',
                         axis=0, method='auto', *, nan_policy='propagate',
                         keepdims=False)
```

Result class `MannwhitneyuResult`; fields `statistic`, `pvalue`, `zstatistic`.
`method` accepts `'auto'`, `'asymptotic'`, `'exact'`, or a `PermutationMethod` instance.

---

## 3. Python: `statsmodels.stats.nonparametric.rank_compare_2indep`

Docs:
<https://www.statsmodels.org/stable/generated/statsmodels.stats.nonparametric.rank_compare_2indep.html>
(version 0.15.0).
Source: <https://github.com/statsmodels/statsmodels/blob/main/statsmodels/stats/nonparametric.py>.

This is **not** a Mann–Whitney U implementation. It tests a probabilistic index using the
Brunner–Munzel asymptotic distribution. It is the most explicit source on interpretation.

### 3.1 Null and alternative

> "Statistics and tests for the probability that x1 has larger values than x2"

> "p is the probability that a random draw from the population of the first sample has a
> larger value than a random draw from the population of the second sample, specifically
>
> p = P(x1 > x2) + 0.5 * P(x1 = x2)"

> "This is a measure underlying Wilcoxon-Mann-Whitney's U test, Fligner-Policello test and
> Brunner-Munzel test, and Inference is based on the asymptotic distribution of the
> Brunner-Munzel test. The half probability for ties corresponds to the use of midranks and
> make it valid for discrete variables."

> "The Null hypothesis for stochastic equality is p = 0.5, which corresponds to the
> Brunner-Munzel test."

### 3.2 Ties and p-value method

Ties enter through midranks and the half-probability term above. There is no continuity
correction and no exact p-value in this function. The function's Note states the assumption
it inherits:

> "Wilcoxon-Mann-Whitney assumes equal variance or equal distribution under the Null
> hypothesis. Fligner-Policello test allows for unequal variances but assumes continuous
> distribution, i.e., no ties. Brunner-Munzel extends the test to allow for unequal variance
> and discrete or ordered categorical random variables."

`use_t` selects the reference distribution:

> "use_t : bool, optional — If use_t is true, the t distribution with Welch-Satterthwaite
> type degrees of freedom is used for p-value and confidence interval. If use_t is false,
> then the normal distribution is used."

Small-sample advice is for Brunner–Munzel, not Mann–Whitney:

> "Brunner and Munzel recommended to estimate the p-value by t-distribution when the size of
> data is 50 or less. If the size is lower than 10, it would be better to use permuted
> Brunner-Munzel test (see [2]) for the test of stochastic equality."

### 3.3 Warnings about median interpretation

This is the key passage:

> "WMW and related tests can only be interpreted as test of medians or tests of central
> location only under very restrictive additional assumptions such as both distributions are
> identical under the equality null hypothesis (assumed by Mann-Whitney) or both
> distributions are symmetric (shown by Fligner-Policello). If the distribution of the two
> samples can differ in an arbitrary way, then the equality Null hypothesis corresponds to
> p=0.5 against an alternative p != 0.5. See for example Conroy (2012) and Divine et al
> (2018)."

It also names the effect-size literature:

> "This measure has been introduced in the literature under many different names relying on
> a variety of assumptions. In psychology, McGraw and Wong (1992) introduced it as Common
> Language effect size for the continuous, normal distribution case, Vargha and Delaney
> (2000) extended it to the nonparametric continuous distribution case as in
> Fligner-Policello."

### 3.4 The statistic and field names

Result class `RankCompareResult`. Fields include:

`statistic` (Brunner–Munzel W), `pvalue`, `s1`, `s2`, `var1`, `var2`, `var`, `var_prob`,
`nobs_1`, `nobs_2`, `nobs`, `mean1`, `mean2`, `prob1`, `prob2`, `somersd1`, `somersd2`,
`df`, `use_t`.

> "prob1 : float — Probability that a random draw from sample 1 is stochastically larger
> than a random draw from sample 2, P(x1 > x2) + 0.5 * P(x1 = x2)."

> "prob2 : float — Probability that a random draw from sample 2 is stochastically larger
> than a random draw from sample 1. Equal to 1 - prob1."

> "somersd1 : float — Somers' D statistic based on prob1, 2 * prob1 - 1."

Methods: `test_prob_superior(value=0.5, alternative="two-sided")`:

> "Test for superiority probability
>
> H0: P(x1 > x2) + 0.5 * P(x1 = x2) = value"

Also `conf_int(value=None, alpha=0.05, alternative="two-sided")` and
`tost_prob_superior(low, upp)`, whose docstring calls `p` "the probability p that
distribution 1 is stochastically superior to distribution 2".

---

## 4. R: `stats::wilcox.test`

Docs: <https://stat.ethz.ch/R-manual/R-devel/library/stats/html/wilcox.test.html>.
The page footer says "Package stats version 4.6.0"; this is the R-devel manual, not
necessarily the current release branch.

### 4.1 Null and alternative

> "Performs one- and two-sample Wilcoxon tests on vectors of data; the latter is also known
> as 'Mann-Whitney' test."

> "Otherwise, if both x and y are given and paired is FALSE, a Wilcoxon rank sum test
> (equivalent to the Mann-Whitney test: see the Note) is carried out. In this case, the null
> hypothesis is that the distributions of x and y differ by a location shift of mu and the
> alternative is that they differ by some other location shift (and the one-sided
> alternative "greater" is that x is shifted to the right of y)."

For the one-sample / paired branch:

> "If only x is given, or if both x and y are given and paired is TRUE, a Wilcoxon signed
> rank test of the null that the distribution of x (in the one sample case) or of x - y (in
> the paired two sample case) is symmetric about mu is performed."

R is the clearest "shift" framing. It does not say "stochastic dominance" anywhere on this
page. It does not define the alternative as a median difference; it explicitly warns
against that reading for the estimate (section 4.4).

### 4.2 Ties, continuity, exact vs asymptotic, sample size

> "By default (if exact is not specified), an exact p-value is computed if the samples
> contain less than 50 finite values. Otherwise, a normal approximation is used. If there
> are ties, exact inference is performed using the conditional/permutation distribution
> given the observed ranks, using an implementation of the Streitberg–Röhmel shift
> algorithm (Streitberg and Röhmel 1986; Streitberg and Röhmel 1987) contributed by Torsten
> Hothorn."

The threshold sentence does not say whether "less than 50" applies to each sample or to
both pooled. The implementation resolves it: `exact <- (n.x < 50) && (n.y < 50)`, so each
sample must have fewer than 50 finite values
(<https://github.com/wch/r-source/blob/trunk/src/library/stats/R/wilcox.test.R>).

> "correct : a logical indicating whether to apply continuity correction in the normal
> approximation for the p-value, or an integer k between 0 and 3 giving the number of
> correction terms to use from the Edgeworth series for the normal approximation."

> "If the normal approximation is used and there are no ties, improved asymptotic p-values
> can be obtained via including up to k = 3 correction terms of the Edgeworth series for the
> normal approximation..."

> "For stability reasons, it may be advisable to use rounded data or to set digits.rank = 7,
> say, such that determination of ties does not depend on very small numeric differences (see
> the example)."

This is the only source in this set that documents tie *detection* (via `digits.rank`) as
opposed to tie *handling*.

### 4.3 The statistic, and the definition dispute

> "statistic — the value of the test statistic with a name describing it."

> "parameter — the parameter(s) for the exact distribution of the test statistic."

> "null.value — the location parameter mu."

> "estimate — an estimate of the location parameter."

The Note is the best short account of why "U" and "W" differ across software:

> "The literature is not unanimous about the definitions of the Wilcoxon rank sum and
> Mann-Whitney tests. The two most common definitions correspond to the sum of the ranks of
> the first sample with the minimum value (m(m+1)/2 for a first sample of size m) subtracted
> or not: R subtracts. It seems Wilcoxon's original paper used the unadjusted sum of the
> ranks but subsequent tables subtracted the minimum."

> "R's value can also be computed as the number of all pairs (x[i], y[j]) for which y[j] is
> not greater than x[i], the most common definition of the Mann-Whitney test."

### 4.4 What it does not test

The strongest warning is about the confidence interval, not the p-value:

> "Note that in the two-sample case the estimator for the difference in location parameters
> does not estimate the difference in medians (a common misconception) but rather the
> median of the difference between a sample from x and a sample from y."

("not" is bold in the original.)

The help page defines the pseudomedian and notes:

> "The pseudomedian of a distribution F is the median of the distribution of (u+v)/2, where
> u and v are independent, each with distribution F. If F is symmetric, then the pseudomedian
> and median coincide."

There is no sentence of the form "this is not a test of equal medians". The warning is
scoped to the estimator. R does not state a median null, but it also does not explicitly
reject one in the test section.

### 4.5 Names

```r
wilcox.test(x, y = NULL,
            alternative = c("two.sided", "less", "greater"),
            mu = 0, paired = FALSE, exact = NULL, correct = TRUE,
            conf.int = FALSE, conf.level = 0.95,
            tol.root = 1e-4, digits.rank = Inf, ...)
```

Returned `htest` fields: `statistic`, `parameter`, `p.value`, `null.value`,
`alternative`, `method`, `data.name`, `conf.int`, `estimate`.

---

## 5. R: `coin::wilcox_test`

Help page: <https://rdrr.io/cran/coin/man/LocationTests.html> (mirror of
`man/LocationTests.Rd`; the quoted text matches the coin 1.4-6 source tarball).
Vignette: <https://cran.r-project.org/web/packages/coin/vignettes/coin.pdf>.
CRAN reference manual: <https://cran.r-project.org/web/packages/coin/refman/coin.html>.
Source: `coin_1.4-6.tar.gz`, file `R/LocationTests.R`.

`coin` is a conditional-inference package. Its documentation is the most explicit
"median difference" framing in this set.

### 5.1 Null and alternative

> "Testing the equality of the distributions of a numeric response variable in two or more
> independent groups against shift alternatives."

> "The null hypothesis of equality, or conditional equality given block, of the distribution
> of y in the groups defined by x is tested against shift alternatives. In the two-sample
> case, the two-sided null hypothesis is H0: mu = 0, where mu = Y1 - Y2 and Ys is the median
> of the responses in the sth sample. In case alternative = "less", the null hypothesis is
> H0: mu >= 0. When alternative = "greater", the null hypothesis is H0: mu <= 0."

So coin simultaneously says "equality of distributions ... against shift alternatives" and
defines the two-sample null as a **median difference of zero**. That is a tension worth
knowing about: the description is distributional, the parameter is a median difference.

> "Confidence intervals for the difference in location are available (except for
> oneway_test()) and computed according to Bauer (1972)."

### 5.2 Ties and p-values

Ties are handled by mid-ranks in the default rank transformation:

> "ties.method — a character, the method used to handle ties: the score generating function
> either uses mid-ranks ("mid-ranks", default) or averages the scores of randomly broken
> ties ("average-scores")."

P-values are conditional, not normal-theory with a continuity correction (from the
`independence_test` help page, which `wilcox_test` passes through to):

> "The conditional null distribution of the test statistic is used to obtain p-values and an
> asymptotic approximation of the exact distribution is used by default (distribution =
> "asymptotic"). Alternatively, the distribution can be approximated via Monte Carlo
> resampling or computed exactly for univariate two-sample problems by setting distribution
> to "approximate" or "exact", respectively."

The vignette adds:

> "The exact null distribution can be approximated by the asymptotic distribution or via
> conditional Monte Carlo resampling for all test procedures, whereas the exact null
> distribution is available for special cases only."

And on the algorithms:

> "For two-sample problems, the shift-algorithm by Streitberg and Röhmel (1986) and
> Streitberg and Röhmel (1987) and the split-up algorithm by van de Wiel (2001) are
> implemented as part of the package."

There is **no** continuity-correction argument or parameter in `coin::wilcox_test`. The
documentation does not discuss a continuity correction at all.

### 5.3 The statistic

`wilcox_test` builds a scalar linear statistic from a rank transformation. The source sets:

```r
object@method <- "Wilcoxon-Mann-Whitney Test"
object@nullvalue <- 0
```

Result accessors are the standard `coin` S4 interface: `statistic()`, `pvalue()`,
`confint()`. The package does not export an `estimate()` accessor. The help page does not
give the statistic a symbol such as U or W. The returned method label is
"Wilcoxon-Mann-Whitney Test".

### 5.4 Names

```r
wilcox_test(object, ...)
## S3 method for class 'formula'
wilcox_test(formula, data, subset = NULL, weights = NULL, ...)
## S3 method for class 'IndependenceProblem'
wilcox_test(object, conf.int = FALSE, conf.level = 0.95, ...)
```

Arguments passed through `...` to `independence_test()` include `distribution`
(`"asymptotic"`, `"approximate"`, `"exact"`, `"none"`), `alternative`
(`"two.sided"`, `"less"`, `"greater"`), and `scores`.

---

## 6. R: `rstatix::wilcox_test`

Help page: <https://rdrr.io/cran/rstatix/man/wilcox_test.html> (rstatix 1.1.0).
CRAN reference manual: <https://cran.r-project.org/web/packages/rstatix/refman/rstatix.html>.

`rstatix` is a pipe-friendly wrapper around `stats::wilcox.test`. It adds no hypothesis
wording of its own.

### 6.1 Null and alternative

> "Provides a pipe-friendly framework to performs one and two sample Wilcoxon tests."

That is the entire description. The Details section repeats R's estimator warning:

> "Note that in the two-sample case the estimator for the difference in location parameters
> does not estimate the difference in medians (a common misconception) but rather the median
> of the difference between a sample from x and a sample from y."

There is no sentence defining the null hypothesis. For that, the page defers to
`?wilcox.test`:

> "Read more about the calculation of the estimate in the details section of the R base
> function wilcox.test() documentation by typing ?wilcox.test in the R console."

### 6.2 Ties, continuity, exact vs asymptotic

All of these are inherited through `...` to `wilcox.test`. The arguments exposed directly
are `exact = NULL` ("a logical indicating whether an exact p-value should be computed") and
`alternative`, `mu`, `paired`. There is no `correct` argument on the `rstatix` surface.

### 6.3 The statistic and output fields

Output is a data frame, not an `htest`. Columns:

`.y.`, `group1`, `group2`, `n`, `n1`, `n2`, `statistic`, `p`, `p.adj`, `method`,
`p.signif`, `p.adj.signif`, `estimate`, `conf.low`, `conf.high` (last three only with
`detailed = TRUE`).

The Note is precise about what `statistic` is:

> "(The statistic is the rank-sum/signed-rank W, which is not a signed difference.)"

`estimate` is the Hodges–Lehmann location shift. The help page says: "With detailed = TRUE,
the estimate is the Hodges-Lehmann location shift of group1 relative to group2, so a positive
estimate means the reference group is shifted higher". With `effect.size = TRUE`, an
independent test adds Cliff's delta and a paired test adds the matched-pairs rank-biserial
correlation.

### 6.4 Names

```r
wilcox_test(data, formula, comparisons = NULL, ref.group = NULL,
            p.adjust.method = "holm", paired = FALSE, exact = NULL,
            alternative = "two.sided", mu = 0, conf.level = 0.95,
            detailed = FALSE, id = NULL, error.as.na = FALSE,
            effect.size = FALSE)
```

---

## 7. Stata: `ranksum` (and `signrank`)

Manual: <https://www.stata.com/manuals/rranksum.pdf>.
This is the current PDF manual entry `[R] ranksum`; its examples load `r19` datasets and the
footer says "Copyright © 1985–2025 StataCorp LLC". The extracted text does not show a product
version number, so I identify it by the dataset and copyright year.

### 7.1 Null and alternative

> "ranksum tests the hypothesis that two independent samples (that is, unmatched data) are
> from populations with the same distribution by using the Wilcoxon rank-sum test, which is
> also known as the Mann–Whitney two-sample statistic (Wilcoxon 1945; Mann and Whitney
> 1947)."

> "For the Wilcoxon rank-sum test, there are two independent random variables, X1 and X2,
> and we test the null hypothesis that X1 ~ X2."

Printed output labels the null in variable terms:

```
H0: mpg(treat==Untreated) = mpg(treat==Treated)
```

Stata's `ranksum` description does not use "stochastic dominance", "shift", "median", or
"location". It uses "same distribution" / "equality of distributions". This is the plainest
distributional framing in the set. (The separate `median` command in the same manual entry
does use "median".)

The `porder` option introduces the probabilistic-index wording:

> "porder displays an estimate of the probability that a random draw from the first
> population is larger than a random draw from the second population."

> "When the porder option is specified, the probability p = U / (n1 n2) is computed."

### 7.2 Ties, continuity, exact vs asymptotic, sample size

> "The data are then ranked without regard to the sample to which they belong. If the data
> are tied, averaged ranks are used."

> "The randomization distribution consists of all the possible values of T resulting from
> the (n choose n1) ways to choose n1 ranks from the set of all n = n1 + n2 observed ranks
> (untied or tied) and assign them to the first sample."

> "exact specifies that the exact p-value be computed in addition to the approximate
> p-value. The exact p-value is based on the actual randomization distribution of the test
> statistic. The approximate p-value is based on a normal approximation to the randomization
> distribution. By default, the exact p-value is computed for sample sizes n = n1 + n2 ≤ 200
> because the normal approximation may not be precise in small samples. The exact
> computation can be suppressed by specifying noexact. For sample sizes larger than 200, you
> must specify exact to compute the exact p-value. The exact computation is available for
> sample sizes n ≤ 1000. As the sample size approaches 1,000, the computation takes
> significantly longer."

The manual's normal approximation is:

```
z = (T - E(T)) / sqrt(Var(T))
```

There is **no continuity-correction term** in this formula. The worked example confirms it:
`T = 128`, `E(T) = 150`, `Var(T) = 295.96`, and `z = -1.279` is exactly
`(128 - 150) / sqrt(295.96)`. So Stata's `ranksum` documents an uncorrected z. That is a
real cross-package difference from SciPy (default correction) and Julia (±0.5).

The variance is exact under ties:

> "This formula for the variance is exact and holds both when there are no ties and when
> there are ties and we use averaged ranks."

### 7.3 The statistic

> "Wilcoxon's test statistic (1945) is the sum of the ranks for the observations in the
> first sample: T = sum R1i"

> "Mann and Whitney's U statistic (1947) is the number of pairs (X1i, X2j) such that
> X1i > X2j."

> "These statistics differ only by a constant: U = T - n1(n1 + 1) / 2"

Note the strict inequality in Stata's U definition. R's Note uses "not greater than" (i.e.
`y[j] <= x[i]`), which counts a tied pair, while Stata's counts it zero times. Both then
identify U with `T - n1(n1+1)/2`, which gives a tied pair weight 0.5. So both pair-count
sentences are tie-naive; see section 9.3.

### 7.4 What it does not test

The `ranksum` entry contains no warning that the test is not a test of medians. It does
ship a separate `median` command and says:

> "median performs a nonparametric k-sample test on the equality of medians."

So Stata keeps the two procedures explicitly separate. The `ranksum` manual does cite
Conroy (2012), "What hypotheses do 'nonparametric' two-group tests actually test?", but
does not paraphrase its warning.

### 7.5 Names and stored results

```stata
ranksum varname [if] [in], by(groupvar) [exact porder]
```

Stored results (underscores are elided by PDF text extraction):
`r(N)`, `r(N_1)`, `r(N_2)`, `r(z)`, `r(Var_a)`, `r(group1)`, `r(sum_obs)`, `r(sum_exp)`,
`r(p)`, `r(p_l)`, `r(p_u)`, `r(p_exact)`, `r(p_l_exact)`, `r(p_u_exact)`, `r(porder)`.

### 7.6 `signrank`, for contrast

Manual: <https://www.stata.com/manuals/rsignrank.pdf>.

> "signrank tests the equality of matched pairs of observations by using the Wilcoxon
> matched-pairs signed-rank test (Wilcoxon 1945). The null hypothesis is that both
> distributions are the same."

But the Methods section gives the parameter as a median:

> "Both the sign test and Wilcoxon signed-rank tests test the null hypothesis that the
> distribution of a random variable D = varname − exp has median zero. The sign test makes
> no additional assumptions, but the Wilcoxon signed-rank test makes the additional
> assumption that the distribution of D is symmetric."

This is a useful model for wording: state the distributional null first, then state the
median parameter and the symmetry assumption that makes it a median test. Stata's
`ranksum` does not do this, but `signrank` does.

---

## 8. Julia: `HypothesisTests.jl` `MannWhitneyUTest`

Docs: <https://juliastats.org/HypothesisTests.jl/stable/nonparametric/#Mann-Whitney-U-test>
(version 0.12.3).
Source: <https://github.com/JuliaStats/HypothesisTests.jl/blob/master/src/mann_whitney.jl>.

This is the most statistically careful documentation in the set. It is also the only one
that gives a level-violation example.

### 8.1 Null and alternative

> "Perform a Mann-Whitney U test of the null hypothesis that x and y are drawn from the same
> distribution, against the alternative that one tends to exceed the other."

> "Equality of the two distributions is what makes the test exact: it renders the pooled
> observations exchangeable, which is what the null distribution of the statistic rests on.
> This is not a test of P(x > y) = P(y > x) alone. That weaker equality permits the two
> distributions to differ in spread, and then the test does not hold its level: for Normal(0,
> 1) against Normal(0, 3) (σ = 3, so three times the spread), where it holds exactly, a
> nominal 0.05 test rejects about 13% of the time at nx, ny = 30, 10, and about 1.7% at 10,
> 30."

(Emphasis on "not" is in the source; I removed the markdown asterisks.)

> "Under a shift model the location estimated is the median of x - y, reported by
> hodgeslehmann."

> "The Mann-Whitney U test is sometimes known as the Wilcoxon rank-sum test."

So Julia's hierarchy is: null is distributional equality; stochastic-exceedance is the
alternative; "median of x - y" is a location parameter **only under a shift model**; and
`P(x > y) = P(y > x)` is explicitly *not* enough.

### 8.2 Exact vs approximate, ties, continuity, sample size

> "MannWhitneyUTest chooses between the exact and the approximate test by the tie pattern
> and the pooled sample size nx + ny: with no tied ranks it is exact for nx + ny ≤ 50, with
> tied ranks for nx + ny ≤ 10, and approximate above whichever of those two applies."

> ":auto (the default) applies the rule above."
>
> ":exact and :approximate force the corresponding test, which is what an analysis that must
> reproduce across versions of this package should do."
>
> "a callable is passed (; nx, ny, ties, tie_adjustment) and must return :exact or
> :approximate."

Exact with ties:

> "In the presence of tied ranks, a p-value is computed by exhaustive enumeration of the
> assignments of the pooled midranks to the smaller sample."

> "The tied route is bounded by MAX_EXACT_ENUMERATION_N: beyond it this test refuses rather
> than enumerate indefinitely, and method = :approximate is the way on."

Approximate variance, with tie adjustment:

```
μ0 = nx ny / 2
σ² = (nx ny / 12) (nx + ny + 1 - a / ((nx + ny)(nx + ny - 1)))
a  = Σ_{t ∈ T} t³ - t
```

> "where T is the set of the counts of tied values at each tied position."

The p-value code applies a 0.5 continuity correction:

```julia
p = 2 * ccdf(Normal(), abs(x.mu - 0.5 * sign(x.mu)) / x.sigma)
```

This is not described in the docstring as "continuity correction"; it is only visible in
the source. The docstring says only "The p-value is computed using a normal approximation
to the distribution of the Mann-Whitney U statistic."

### 8.3 The statistic and fields

`ExactMannWhitneyUTest` / `ApproximateMannWhitneyUTest` fields:

`U`, `ranks`, `tie_adjustment`, `nx`, `ny`, `median`, `x`, `y`; the approximate type adds
`mu`, `sigma`.

The printed output labels:

```
Mann-Whitney-U statistic:
rank sums:
adjustment for ties:
normal approximation (μ, σ):
```

`population_param_of_interest` is defined in source as:

```julia
("Location shift", 0, hodgeslehmann(x))
```

So the package reports "Location shift" as the parameter of interest even though the null
is distributional.

### 8.4 What it does not test

The passage in 8.1 is the explicit warning. Two more points are worth quoting:

> "Equality of the two distributions is what makes the test exact: it renders the pooled
> observations exchangeable, which is what the null distribution of the statistic rests on."

> "The confidence interval inverts the same approximation, rather than the exact null
> distribution."

The second sentence is a warning about coverage under the approximate route, not about
interpretation.

### 8.5 Names

```julia
MannWhitneyUTest(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; method = :auto)
ExactMannWhitneyUTest(x, y)
ApproximateMannWhitneyUTest(x, y)
```

Generic API: `pvalue(test; tail = :both)`, `confint(test; level = 0.95, tail = :both)`,
`hodgeslehmann(test)`. Tails are `:left`, `:right`, `:both`, not "less"/"greater".

---

## 9. Cross-source comparison

### 9.1 Hypothesis language

| Source | Null | Alternative | Location word | Median word |
| --- | --- | --- | --- | --- |
| SciPy | distributions equal | stochastically less/greater; distributions not equal | "location" | absent |
| statsmodels | `p = 0.5` (stochastic equality) | `p != 0.5` | "central location" | "test of medians" (only under assumptions) |
| R `stats` | location shift of `mu` | other location shift | "location shift" | only in warning about estimate |
| `coin` | median difference `mu = 0` (two-sample) | shift | "shift alternatives", "difference in location" | "median of the responses" |
| `rstatix` | inherited from R | inherited | "location parameter" | in copied warning |
| Stata `ranksum` | same distribution | not stated as ordered | none | none |
| Stata `signrank` | same distribution; `D` median zero | not stated as ordered | none | "median zero" |
| Julia | same distribution | "one tends to exceed the other" | "Location shift" (parameter) | "median of x - y" under shift model |

No source in this set uses the noun "stochastic dominance". SciPy and statsmodels use the
adverb ("stochastically less", "stochastically greater", "stochastically larger"); Stata and
Julia avoid the term altogether.

### 9.2 Ties, continuity, exact p-values

| Source | Tie handling | Continuity correction | Exact rule |
| --- | --- | --- | --- |
| SciPy | average ranks; asymptotic "correcting for ties"; exact "No correction is made for ties" | default `True`, 1/2, asymptotic only | exact if one sample ≤ 8 and no ties; permutation recommended for ties and n < ~10 |
| statsmodels | midranks; `0.5 * P(x1 = x2)` | none | none (asymptotic Brunner–Munzel) |
| R `stats` | average ranks; exact uses conditional/permutation distribution given observed ranks | `correct = TRUE`; optional Edgeworth `k = 0..3` | exact if samples < 50 finite values |
| `coin` | mid-ranks default; `"average-scores"` option | none documented | `distribution = "exact"`, univariate two-sample only |
| `rstatix` | inherited | inherited | `exact = NULL`, inherited |
| Stata `ranksum` | averaged ranks; exact randomization distribution includes tied ranks | none in the displayed z formula | exact by default for n ≤ 200; available to n ≤ 1000 |
| Julia | midranks; exact enumeration with ties | ±0.5 in p-value code | exact for nx+ny ≤ 50 (no ties) or ≤ 10 (ties) |

### 9.3 Statistic naming

| Source | Symbol | Definition given |
| --- | --- | --- |
| SciPy | `U` | U statistic for sample x; `U2 = nx ny - U1`; `R1 = U1 + nx(nx+1)/2` |
| statsmodels | `W` | Brunner–Munzel W; effect is `prob1 = P(x1 > x2) + 0.5 P(x1 = x2)` |
| R `stats` | `W` | rank sum minus `m(m+1)/2`; equivalently count of pairs with `y[j] <= x[i]` |
| `coin` | none | scalar linear statistic from rank transformation |
| `rstatix` | `W` | rank-sum/signed-rank W |
| Stata | `T`, `U` | `T` = rank sum; `U` = count of pairs with `X1i > X2j`; `U = T - n1(n1+1)/2` |
| Julia | `U` | rank sum minus `nx(nx+1)/2`; printed as "Mann-Whitney-U statistic" |

The `<=` versus `>` difference between R and Stata is not a typo in either manual, but it
is also not the whole story. With no ties, `#(y <= x)` and `#(x > y)` are the same count, so
the two prose definitions coincide. With ties they do not: R's prose counts a tied pair once,
Stata's counts it zero times. Both manuals then identify the statistic with the midrank
expression `T - n1(n1+1)/2`, which gives a tied pair weight 0.5. So both pair-count sentences
are tie-naive summaries of a midrank statistic. Do not use either sentence as a precise
definition when ties are present.

None of the sources uses "AUROC" or "c-statistic" for this test. The closest terms are
statsmodels' "probability of superiority" / "Common Language effect size" and Stata's
`porder`. If you want AUROC language, you must add it yourself; no package in this set
sanctions it.

### 9.4 What the test does not test

| Source | Explicit warning? | Wording |
| --- | --- | --- |
| SciPy | no standalone warning | "often used as a test of difference in location"; alternatives only under "more restrictive set of assumptions" |
| statsmodels | yes, strong | "can only be interpreted as test of medians ... only under very restrictive additional assumptions" |
| R `stats` | yes, but scoped to estimate | "does not estimate the difference in medians (a common misconception)" |
| `coin` | no; defines a median null | `H0: mu = 0`, `mu = Y1 - Y2`, `Ys` is the median |
| `rstatix` | copies R's estimate warning | "does not estimate the difference in medians" |
| Stata `ranksum` | no | separate `median` command |
| Julia | yes, strongest | "This is not a test of P(x > y) = P(y > x) alone" |

---

## 10. Reusable terms and phrases

| Term / move | Exact quote | Source |
| --- | --- | --- |
| Plain null | "the distribution underlying sample x is the same as the distribution underlying sample y" | SciPy |
| Plain alternative | "one tends to exceed the other" | Julia |
| Stochastic ordering | "the distribution underlying x is stochastically less than the distribution underlying y" | SciPy |
| Shift null | "the distributions of x and y differ by a location shift of mu" | R `stats` |
| Shift alternative | "they differ by some other location shift" | R `stats` |
| Median null | "mu = Y1 - Y2 and Ys is the median of the responses in the sth sample" | `coin` |
| Probabilistic index | "p = P(x1 > x2) + 0.5 * P(x1 = x2)" | statsmodels |
| Probability of superiority | "Test for superiority probability" | statsmodels |
| Common language effect size | "Common Language effect size" | statsmodels |
| Stata porder | "probability that a random draw from the first population is larger than a random draw from the second population" | Stata |
| U as pair count | "the number of pairs (X1i, X2j) such that X1i > X2j" | Stata |
| U as pair count, R | "the number of all pairs (x[i], y[j]) for which y[j] is not greater than x[i]" | R `stats` |
| Rank sum relation | "R1 = U1 + x.shape[axis] * (x.shape[axis] + 1) / 2" | SciPy |
| Median trap | "does not estimate the difference in medians (a common misconception)" | R `stats`, `rstatix` |
| Median trap, strong | "can only be interpreted as test of medians ... only under very restrictive additional assumptions" | statsmodels |
| Not a test of P(x>y) | "This is not a test of P(x > y) = P(y > x) alone." | Julia |
| Exchangeability | "it renders the pooled observations exchangeable" | Julia |
| Ties, SciPy | "correcting for ties" | SciPy |
| Ties, Stata | "If the data are tied, averaged ranks are used." | Stata |
| Ties, coin | "mid-ranks" | `coin` |
| No tie correction | "No correction is made for ties." | SciPy |
| Continuity rationale | "reduces the distance between the test statistic and the mean ... by 0.5" | SciPy |
| Exact rule, Julia | "with no tied ranks it is exact for nx + ny ≤ 50, with tied ranks for nx + ny ≤ 10" | Julia |
| Exact rule, Stata | "the exact p-value is computed for sample sizes n = n1 + n2 ≤ 200" | Stata |
| Exact rule, R | "an exact p-value is computed if the samples contain less than 50 finite values" | R `stats` |

---

## 11. Parameter and result field map

### SciPy

Parameters: `x`, `y`, `use_continuity`, `alternative`, `axis`, `method`, `nan_policy`,
`keepdims`.
Result: `statistic`, `pvalue`, `zstatistic` (class `MannwhitneyuResult`).

### statsmodels

Parameters: `x1`, `x2`, `use_t`.
Result: `statistic`, `pvalue`, `s1`, `s2`, `var1`, `var2`, `var`, `var_prob`, `nobs_1`,
`nobs_2`, `nobs`, `mean1`, `mean2`, `prob1`, `prob2`, `somersd1`, `somersd2`, `df`,
`use_t` (class `RankCompareResult`).
Methods: `test_prob_superior`, `tost_prob_superior`, `conf_int`, `effectsize_normal`,
`summary`.

### R `stats`

Parameters: `x`, `y`, `alternative`, `mu`, `paired`, `exact`, `correct`, `conf.int`,
`conf.level`, `tol.root`, `digits.rank`.
Result fields: `statistic`, `parameter`, `p.value`, `null.value`, `alternative`, `method`,
`data.name`, `conf.int`, `estimate`.

### `coin`

Parameters: `formula`, `data`, `subset`, `weights`, `conf.int`, `conf.level`,
`distribution`, `alternative`, `scores`.
Result: S4 object; accessors `statistic()`, `pvalue()`, `confint()`.
Method label: `"Wilcoxon-Mann-Whitney Test"`; null value `0`.

### `rstatix`

Parameters: `data`, `formula`, `comparisons`, `ref.group`, `p.adjust.method`, `paired`,
`exact`, `alternative`, `mu`, `conf.level`, `detailed`, `id`, `error.as.na`,
`effect.size`.
Columns: `.y.`, `group1`, `group2`, `n`, `n1`, `n2`, `statistic`, `p`, `p.adj`, `method`,
`p.signif`, `p.adj.signif`, `estimate`, `conf.low`, `conf.high`.

### Stata

Syntax: `ranksum varname [if] [in], by(groupvar) [exact porder]`.
Stored: `r(N)`, `r(N_1)`, `r(N_2)`, `r(z)`, `r(Var_a)`, `r(group1)`, `r(sum_obs)`,
`r(sum_exp)`, `r(p)`, `r(p_l)`, `r(p_u)`, `r(p_exact)`, `r(p_l_exact)`, `r(p_u_exact)`,
`r(porder)`.

### Julia

Constructor: `MannWhitneyUTest(x, y; method = :auto)`.
Fields: `U`, `ranks`, `tie_adjustment`, `nx`, `ny`, `median`, `x`, `y`; approximate adds
`mu`, `sigma`.
Functions: `pvalue(test; tail)`, `confint(test; level, tail)`, `hodgeslehmann(test)`.

---

## 12. Gaps, ambiguities, and traps

1. **SciPy never says "median".** Zero occurrences on the 1.18.0 page. If you want to
   justify a median null, SciPy is not a source for it.
2. **SciPy's exact test ignores ties and does not warn at runtime.** The docs say it "will
   not raise errors or warnings if there are ties", and recommend a permutation test for
   small tied samples. This is a documented correctness caveat, not a tie-handling feature.
3. **SciPy's `zstatistic` doc says `method = 'approx'`.** The accepted value is
   `'asymptotic'`. A small documentation bug.
4. **R's exact threshold is ambiguous in prose, clear in code.** "if the samples contain
   less than 50 finite values" does not say per sample or pooled. The source uses
   `exact <- (n.x < 50) && (n.y < 50)`, i.e. each sample must have fewer than 50 finite
   values. Quote the code if you need the precise rule.
5. **R warns about the estimate, not the test.** The "common misconception" sentence is
   about the Hodges–Lehmann estimator, not about the p-value. Quoting it as a warning about
   the test would overstate R's position.
6. **R defines the null as a shift, then says the estimate is not a median difference.**
   That is coherent only if you keep "location shift" and "median difference" distinct.
7. **`coin` mixes distributional and median language.** The description says "equality of
   the distributions ... against shift alternatives"; the details define the two-sample null
   as a median difference. Quote whichever you need, but do not merge the two sentences.
8. **`rstatix` has no null statement.** It is a wrapper and defers to `wilcox.test`. Do not
   cite `rstatix` for a hypothesis definition.
9. **Stata's z has no continuity correction.** The formula and the worked example agree.
   Do not describe Stata as continuity-corrected.
10. **Stata and R give tie-naive pair-count definitions.** Stata: strict `>`; R: `<=`.
    Both then identify the statistic with `T - n1(n1+1)/2`, which weights a tied pair 0.5.
    The prose definitions therefore do not match the midrank arithmetic when ties are
    present. This is a documentation gap in both manuals, not a difference in the test.
11. **Julia's `P(x > y)` warning is unusual and strong.** It says the test does not hold
    its level if you only assume `P(x > y) = P(y > x)`. This is the best quote for "not a
    test of probability of superiority alone", but it is a stronger claim than most packages
    make. Attribute it to Julia.
12. **No package in this set gives a CLES conversion tied to the Mann–Whitney U statistic
    itself.** statsmodels names "Common Language effect size" as one label for the
    probabilistic index `p` that underlies WMW, but its function is Brunner–Munzel-based,
    not `scipy.stats.mannwhitneyu`. Do not attribute CLES wording to SciPy.
13. **SciPy gives two slightly different exact cutoffs.** The `method='auto'` bullet says
    exact when "the size of one of the samples is less than or equal to 8"; the Notes say
    exact is recommended when "either sample size is less than 8". Pick one and state it
    explicitly if you copy the rule.

---

## 13. Coverage note

Not covered: MATLAB `ranksum` (the MathWorks page returned HTTP 406 to this environment) and
SAS `PROC NPAR1WAY` (not attempted). SciPy cites the MATLAB `ranksum` page in its
references, so MATLAB would be worth adding if a browser fetch is available.

---

## 14. Source list

1. SciPy 1.18.0, `scipy.stats.mannwhitneyu` —
   <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html>;
   source <https://github.com/scipy/scipy/blob/v1.18.0/scipy/stats/_mannwhitneyu.py>
2. statsmodels 0.15.0, `rank_compare_2indep` —
   <https://www.statsmodels.org/stable/generated/statsmodels.stats.nonparametric.rank_compare_2indep.html>;
   source <https://github.com/statsmodels/statsmodels/blob/main/statsmodels/stats/nonparametric.py>
3. R 4.6.0 (R-devel), `stats::wilcox.test` —
   <https://stat.ethz.ch/R-manual/R-devel/library/stats/html/wilcox.test.html>;
   source <https://github.com/wch/r-source/blob/trunk/src/library/stats/R/wilcox.test.R>
4. `coin` 1.4-6, `LocationTests` help page —
   <https://rdrr.io/cran/coin/man/LocationTests.html>;
   CRAN reference manual <https://cran.r-project.org/web/packages/coin/refman/coin.html>;
   vignette <https://cran.r-project.org/web/packages/coin/vignettes/coin.pdf>;
   source `coin_1.4-6.tar.gz`, `man/LocationTests.Rd`, `R/LocationTests.R`
5. `rstatix` 1.1.0, `wilcox_test` —
   <https://rdrr.io/cran/rstatix/man/wilcox_test.html>;
   CRAN reference manual <https://cran.r-project.org/web/packages/rstatix/refman/rstatix.html>;
   source `rstatix_1.1.0.tar.gz`, `R/wilcox_test.R`
6. Stata manual, `[R] ranksum` (r19 examples; © 2025) —
   <https://www.stata.com/manuals/rranksum.pdf>
7. Stata manual, `[R] signrank` — <https://www.stata.com/manuals/rsignrank.pdf>
8. `HypothesisTests.jl` 0.12.3, Mann–Whitney U —
   <https://juliastats.org/HypothesisTests.jl/stable/nonparametric/#Mann-Whitney-U-test>;
   source <https://github.com/JuliaStats/HypothesisTests.jl/blob/master/src/mann_whitney.jl>;
   version <https://github.com/JuliaStats/HypothesisTests.jl/blob/master/Project.toml>
