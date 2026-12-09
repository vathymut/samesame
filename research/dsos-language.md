# D-SOS language: the R `dsos` package and primary sources

Research note for terminology and explanatory wording.
Compiled 2026-12-03. Package version checked: **`dsos` 0.1.2** (CRAN, published 2023-02-19).

Scope: the CRAN package page and reference manual, the package source tarball (including
`R/` and the vignette sources), both CRAN vignettes, the UAI 2022 paper (PMLR 180:959–968)
and its supplementary material, the arXiv v4 HTML, the author's first-party blog, the
GitHub repositories, and the Python implementation in this repository.

The short version: **D-SOS has a precise, narrow vocabulary of its own.** It talks about a
*reference (training) sample* and a *test (new) sample*, a *score function*, *outlier
scores*, *contamination rates*, *weighted thresholds*, and the *weighted AUC (WAUC)*. It
does **not** use "harm label", "protected group", "target group", `alpha`, or "AURC".
Those terms should not be projected onto D-SOS without saying that they are a translation.

---

## 1. What "adverse shift" means

### 1.1 There is no numbered formal definition

The paper does not contain a "Definition 1" of *adverse shift*. It defines the concept
operationally, through (a) a verbal contrast with tests of equal distribution, and (b) a
one-sided hypothesis about the WAUC. The package documentation uses the same verbal
formula.

The most compact definition, repeated almost verbatim in the abstract, the vignette, and
the README:

> "D-SOS holds that the new (test) sample is not substantively worse than the reference
> (training) sample, and not that the two are equal."
> — Kamulete (2022), abstract, <https://proceedings.mlr.press/v180/kamulete22a.html>

> "Colloquially, the `D-SOS` null hypothesis holds that the new sample is not substantively
> worse than the old sample, and not that the two are equal."
> — *A 10-minute Crash Course* vignette,
> <https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html>

> "`dsos` tests for no adverse shift based on outlier scores. Colloquially, these tests
> check whether the new sample is not substantively worse than the old sample, not if the
> two are equal as tests of equal distributions do."
> — README, <https://github.com/vathymut/dsos>

The package Description phrases it as a test *for no adverse shift*:

> "Test for no adverse shift in two-sample comparison when we have a training set, the
> reference distribution, and a test set. The approach is flexible and relies on a robust
> and powerful test statistic, the weighted AUC."
> — CRAN package page / reference manual,
> <https://cran.r-project.org/web/packages/dsos/index.html>

### 1.2 The hypotheses, verbatim

From §3 of the paper:

> "The null of no adverse shift H₀^{ds} is that most instances in the test set are not
> worse than those in the training set. The alternative H₁^{ds} is that the test set
> contains more outliers than expected, if the training set is the reference distribution.
> D-SOS specifies its null as H₀^{ds}: T₀ ≤ T | H₀ against the alternative
> H₁^{ds}: T₀ > T | H₀. T₀ is the observed WAUC and T | H₀, the WAUC under the null of
> exchangeable samples."
> — Kamulete (2022), §3, p. 961,
> <https://proceedings.mlr.press/v180/kamulete22a/kamulete22a.pdf>

Notes on this passage:

- The null is **one-sided and composite**, not a point null of equality. It says the test
  sample is *not worse* (in the weighted sense), allowing it to be better.
- The paper's own gloss uses "most instances" ("most instances in the test set are not
  worse"). The formal statement replaces "most" with the statistic inequality
  `T₀ ≤ T | H₀`.
- "Exchangeable samples" is the permutation/calibration device: under H₀ the train and
  test scores are exchangeable, so labels can be shuffled.
- The package's print method renders the same direction as
  `Alternative hypothesis: Pr(WAUC >= …)` and `=> the test set is worse off than training.`
  (See §4.2.)

Notation note: the PDF text layer renders the superscript as `Hds 0`; the notation above is
normalized to `H₀^{ds}`. The wording is verbatim.

### 1.3 "Non-negligible" is a design property, not a threshold

The title phrase *non-negligible adverse shifts* is operationalized by the weighting
scheme, not by a user-supplied effect size. The relevant passages:

> "The goal of D-SOS is to detect non-negligible adverse shifts."
> — Kamulete (2022), §1, p. 959

> "The weights in Equation (3) shift most of the mass from low to high-threshold regions.
> As a result, D-SOS is highly tolerant of negligible shifts associated with low scores,
> and conversely, it is attentive to the shifts associated with high scores."
> — Kamulete (2022), §3, p. 961

> "Even when the difference is small or negligible, tests of equal distributions reject
> the null hypothesis of no difference."
> — Kamulete (2022), §1, p. 959; also in the vignette

So "non-negligible" means: a shift that survives the down-weighting of low-score regions.
It is *not* a minimum mean difference, an equivalence margin, or a pre-set accuracy drop.
The paper is explicit that D-SOS avoids the latter (see §5).

The complementary term is **benign**:

> "However, not all changes in distribution are a cause for concern – some changes are
> benign."
> — Kamulete (2022), §1, p. 959; vignette

> "They are unable, by definition, to detect whether the shift is benign or not."
> — vignette, on tests of equal distributions

### 1.4 The author's plain-language framing

The first-party blog post is the most quotable source for the motivating question:

> "Sometimes the pertinent question is, **are we worse off?**"
> — *Are you OK? Test for harmful (adverse) shift*, 2023-01-03,
> <https://vathymut.org/posts/2023-01-03-are-you-ok/>

> "The Question © – that is, once more so you don't forget, are we worse off? – is what I
> mean when I say testing for harmful or adverse shift."
> — same post

> "As we know all too well, *different* does not mean *inferior*. We need a better test."
> — same post

This is also where "harmful" appears as a synonym for "adverse". It is explanatory prose,
not a data label. See §3.

---

## 2. The statistic: weighted AUC (WAUC)

### 2.1 Exact names

The canonical name in the package and paper is **weighted AUC**, abbreviated **WAUC**.

> "a robust and powerful test statistic, the weighted AUC"
> — CRAN Description

> "the weighted AUC (WAUC), the test statistic"
> — reference manual, `at_from_os` / `pt_from_os`

> "The weighted area under the receiver operating characteristic curve (WAUC) is a robust
> statistic that is invariant to changes in levels so long as the underlying ranking is
> unaffected."
> — Kamulete (2022), §3, p. 961

The print method spells it both ways: `test statistic (weighted AUC/WAUC)`.

**Not used anywhere in the R package or the paper:** "AURC", "area under the risk-coverage
curve", "tail-weighted AUC". A package-wide text search found no occurrence of `AURC` or
`tail-weighted`. The phrase **"tail-weighted AUC"** appears in the Python port's
documentation in this repository (see §7.1), not in the upstream R sources.

### 2.2 The formula, verbatim

Define the score function φ, the threshold score `s`, and the contamination rate:

> "The proportion above the threshold s in dataset o is in effect the contamination rate
> C^o(s) = Pr(φ(x_i^o) ≥ s). The contamination rate is the complementary CDF of the
> scores, F^o(s) = 1 − C^o(s)."
> — Kamulete (2022), §3, p. 960

The weights:

> "The D-SOS weights w are specified as
> w(s) = (F^{tr}(s))²."
> — Kamulete (2022), Eq. (3), p. 961

The statistic:

> "The WAUC, denoted T, can be written as
> T = ∫ F^{tr}(s) · f^{te}(s) · w(s) · d(s)."
> — Kamulete (2022), Eq. (4), p. 961

(PDF text layer note: the PDF sometimes spaces this as "W AUC"; the notation is WAUC, as
in the HTML version.)

> "T in Equation (4) is formally the D-SOS test statistic for adverse shift."
> — Kamulete (2022), §3, p. 961

In the R implementation (`R/wauc-statistic.R`), the weighted ROC area is computed as
`sum(rect_area, triangle_area)`, with the threshold weight obtained from
`weights_from_contamined(contamination_rate) = (contamination_rate - 1)^2`. Since
`contamination_rate = 1 - Fn(os)`, this equals `Fn(os)^2`, i.e. the squared training ECDF
at the threshold. The code comment says:

> "Computes the weighted AUC with the weighting scheme described in Kamulete, V. M. (2021).
> This assumes that the training set is the reference distribution and specifies a
> particular functional form to derive weights from threshold scores."
> — `wauc_from_os` documentation, reference manual

### 2.3 Intuition, verbatim

The paper's explanation is worth reusing closely:

> "D-SOS constructs a test statistic based on the score ranks, not on the levels. The
> weighted area under the receiver operating characteristic curve (WAUC) is a robust
> statistic that is invariant to changes in levels so long as the underlying ranking is
> unaffected."
> — §3, p. 961

> "The (W)AUC is also threshold-invariant, meaning that it averages (discriminative)
> performance over thresholds of varying importance. The upside is we do not have to commit
> to a single threshold. The downside is, if not careful, the (W)AUC summarizes performances
> over irrelevant regions e.g. low-threshold regions. As a generalization of the AUC, the
> WAUC puts non-uniform weights on thresholds [Li and Fine, 2010]. D-SOS seizes on this to
> give more weight to the outlying regions of the data."
> — §3, p. 961

> "These data-driven (adaptive) weights conform to the training (reference) distribution,
> relieving us of the burden of introducing additional hyperparameters."
> — §3, p. 961

> "When projecting to the outlier subspace, high scores imply unusual points, whereas both
> tails are viewed as extremes in the Zhang framework."
> — §3, p. 961

> "The weights in the WAUC discount the safe regions of the distribution."
> — §1, p. 959

For the score direction:

> "For all these scores, higher is *worse*: higher scores indicate that the observation is
> diverging from the desired outcome or that it does not conform to the training set."
> — vignette

> "More generally, higher scores, e.g. wider prediction intervals and larger residuals,
> indicate worse outcomes; the higher the score, the more unusual the observation."
> — Kamulete (2022), §3, p. 961

### 2.4 What the statistic is not

- It is **not AUROC**. WAUC is an AUC-like statistic with non-uniform threshold weights;
  the package print calls it "weighted AUC/WAUC". The Python port says explicitly,
  "Tail-weighted AUC; this is not AUROC."
- It is **not AURC** (area under the risk-coverage curve). That string does not occur.
- It is **not** a test of equal distributions. The paper contrasts the two repeatedly.
- It is **not** a per-instance outlier score. It is a sample-level statistic:
  > "Inference is at the sample level. At the instance level, we may want to check if a
  > given test point is an outlier to the training set."
  > — §4, p. 962

---

## 3. "Harm" label, "protected group", "reference group", "target group"

This is the part where vocabulary from fairness testing and from the Python port can leak
into D-SOS docs. The upstream sources are clear.

| Term | Present in R `dsos` / paper? | What the sources actually say |
|---|---|---|
| **harm label** | No | No `harm` column, argument, or label exists. "Harmful" appears only as a synonym for "adverse" in prose (blog: "testing for harmful or adverse shift"; paper: "detecting harmful shifts", "benign or harmful"). The package has zero occurrences of "harm". |
| **protected group** | No | No protected attribute, group variable, or fairness framing appears anywhere in the package, paper, or vignettes. A text search for `protected` returns nothing. |
| **reference group** | Not as "group" | The sources say **"reference (training) sample"**, **"reference set"**, **"reference distribution"**. E.g. "the training set, the reference distribution" (CRAN Description); "Outlier scores in training (reference) set" (`os_train`); "the training set is the reference distribution" (paper). |
| **target group** | No | The sources say **"test sample"**, **"test set"**, **"new sample"**. The word `target` does not occur in the paper or vignettes. In ML, "target" also means the outcome label, which the package avoids. |
| **source** | Internal only | `source` is a ggplot factor with levels `"Train"` and `"Test"` in `prep_os_data()` (`R/dsos-s3.R`). It is not a public argument or result field. |
| **label** | Internal only | `label` is the pooled origin indicator `c(rep(0L, n_train), rep(1L, n_test))` inside `wauc_from_os()`, and a synthetic `0/1` column in `stack_data()`. It marks train vs test, not harm or protected status. |

Implications for documentation:

1. Do not write "harm label" as if D-SOS consumed one. D-SOS consumes a **score** whose
   direction the user declares ("higher is worse"). The user supplies the semantics of the
   score, not a harm annotation.
2. Do not write "protected group". D-SOS is a two-sample test on score vectors. It has no
   group attribute. If a doc wants to apply it to demographic groups, that is an
   application choice and must be described as such, not as D-SOS terminology.
3. The closest correct mapping is:
   - reference group → **reference (training) sample** / **reference distribution**
   - target group → **test (new) sample**
   - harm framing → **outlier score with "higher is worse" direction**
4. The Python port in this repository uses `source` and `target` for the two samples, and
   uses `harm` as a result-object variable in examples. That naming is a port choice, not
   upstream D-SOS language. See §7.1.

The paper's own framing is about *training precedes test*, not about protected groups:

> "Secondly, tests of equal distributions ignore that the training set precedes the test
> set, and not vice versa. D-SOS, like tests of goodness-of-fit, improve on the former
> because they use the training set as the reference distribution."
> — §3, p. 962

---

## 4. p-values, significance, and interpretation

### 4.1 The p-value is a one-sided upper-tail probability

The permutation test counts how often a permuted statistic is at least the observed one
(`smc_pvalue()`: `gen_stat >= test_stat`, via `simctest`). The paper's Algorithm 1 gives
the asymptotic version:

> "Output: p-value = 1 − Pr(T ≤ T₀)"
> — Kamulete (2022), Algorithm 1, p. 963

The asymptotic null:

> "Given the weights in Equation 3, the WAUC under the null T | H₀ is asymptotically
> normally distributed as T | H₀ ∼ N(1/12, σ(n^{tr}, n^{te})) with mean = 1/12 and standard
> deviation σ(n^{tr}, n^{te}), which depends on the sample sizes."
> — §5, p. 963

The R implementation follows this exactly: `asymptotic_pvalue()` computes
`1 - pnorm(obs, mean = 1/12, sd = sd_null)`.

The test is explicitly one-sided:

> "The frequentist test converts the one-sided (one-tailed) p-value to the Bayes factor"
> — reference manual, `bf_compare`

### 4.2 How the package reports significance

The `print.outlier.test` method prints (template; angle brackets are placeholders, not
literal output):

```text
Frequentist test for no adverse shift

p-value = <...>, test statistic (weighted AUC/WAUC) = <...>
Alternative hypothesis: Pr(WAUC >= <...>)
=> the test set is worse off than training.
Sample sizes: <n_train> in training and <n_test> in test set.
```

The `print.outlier.bayes` method prints:

```text
Bayesian test for no adverse shift

Bayes factor (BF) = <...>, cutoff (weighted AUC/WAUC) = <...>
Model: bayesian bootstrap with <n> replicates (simulations)
BF's numerator: Pr(WAUC >= <...>)
BF's denominator: Pr(WAUC < <...>)
=> BF > 3 favors view that the test set is worse off than training.
Sample sizes: <n_train> in training and <n_test> in test set.
```

Note the wording quirk: the line labelled `Alternative hypothesis:` is actually the
upper-tail probability `Pr(WAUC >= observed)`, not a formal hypothesis. The formal
alternative in the paper is `H₁^{ds}: T₀ > T | H₀`. Do not treat the print label as the
definition of H₁.

### 4.3 The README's interpretation language

> "In all cases, we fail to reject the null of no adverse shift."
> — README, null example

> "We would reject the null of no adverse shift in all cases: the test set is worse off
> relative to the reference (training) scores."
> — README, shifted example

This is the package's own "significant result" sentence: reject the null, conclude the test
set is worse off relative to the reference scores. It does not say "the distributions
differ".

### 4.4 The s-value explanation

The vignette and paper use `s = −log₂(p)` as an interpretive device. This is **not** an R
API parameter or result field; it is reporting language.

> "Let s and p denote s−value and p−value. The results are reported on the s = − log2(p)
> scale because it is intuitive. An s−value of k can be interpreted as seeing k independent
> coin flips with the same outcome – all heads or all tails – if the null is that of a fair
> coin. This conveys how incompatible the data is with the null."
> — vignette

> "Two-sample classification, standing in for tests of equal distributions, is incompatible
> with the null of no adverse shift (a s−value of around 8)."
> — vignette

### 4.5 What a significant result does and does not mean

**Does mean (per the sources):**

- The observed WAUC is large relative to its null distribution.
- The test set is "worse off relative to the reference (training) scores" (README).
- The test set "contains more outliers than expected, if the training set is the reference
  distribution" (paper, H₁).

**Does not mean:**

- It does **not** mean the two distributions are equal, or that a non-significant result
  proves equality. The null itself is "not substantively worse", not "equal":
  > "the `D-SOS` null hypothesis holds that the new sample is not substantively worse than
  > the old sample, and not that the two are equal."
  > — vignette
- It does **not** mean a *benign* shift is absent. D-SOS is one-sided by design and does
  not reject when the test set is cleaner:
  > "When the test set is cleaner than the training set, tests of goodness-of-fit and of
  > equal distributions both reject the null of no difference, whereas D-SOS by design does
  > not reject its null of no adverse shift. These shifts do not trigger the alarm as they
  > otherwise would had D-SOS been a two-tailed test."
  > — paper, §3, p. 961
- The sources do not describe feature-level attribution. The paper frames inference at the
  sample level (quoted in §2.4), so a D-SOS result does not say which feature or region
  caused the shift.
- It does **not** by itself establish real-world harm. The R docs do not state this caveat
  explicitly. The Python port does:
  > "A small p-value is evidence against the permutation null, not proof of real-world
  > harm."
  > — `samesame.Dsos` docs,
  > <https://vathymut.github.io/samesame/reference/dsos/>

### 4.6 The validity caveat that affects the p-value

The p-value is only valid if the scores mimic out-of-sample behaviour. This is repeated in
the reference manual Notes:

> "The outlier scores should all mimic out-of-sample behaviour. Mind that the training
> scores are not in-sample and thus, biased (overfitted) while the test scores are
> out-of-sample. The mismatch – in-sample versus out-of-sample scores – voids the test
> validity. A simple fix for this is to get the training scores from an indepedent (fresh)
> validation set; this follows the train/validation/test sample splitting convention and
> the validation set is effectively the reference set or distribution in this case."
> — reference manual, Notes (typo "indepedent" is in the source)

The paper states the underlying reason:

> "The asymptotic null distribution of the WAUC, however, is invalid when the same data is
> used both for calibration and scoring. We circumvent this issue with permutations, sample
> splitting, and/or out-of-bag predictions."
> — §5, p. 962

This is the single most important interpretive caveat for docs: a D-SOS p-value is not
just "a p-value"; it is conditional on the score calibration being out-of-sample.

---

## 5. `alpha`, negligibility thresholds, and the equivalence/noninferiority framing

### 5.1 There is no `alpha`

The R API has **no `alpha` argument**, no `conf.level`, and no significance-level default.
A package-wide search for `alpha` finds it only in a test fixture:

```r
alpha <- 0.05
expect_gt(at_from_os(tr, te)$p_value, alpha)
```

That is `tests/testthat/test-inliers-versus-outliers.R`, not the public API. Users compare
`p_value` to their own threshold; the package does not choose one.

### 5.2 There is no equivalence margin

This is a deliberate design claim in the paper, not an omission:

> "Firstly D-SOS does not need to specify the equivalence margin, the minimum meaningful
> difference needed to sound the alarm [Wellek, 2010]. This margin is often a prerequisite
> of noninferiority tests and similar approaches. Choosing this margin or minimum effect
> size is often a non-trivial task, requiring substantive domain knowledge [Betensky, 2019].
> D-SOS sidesteps margin elicitation from experts and relies solely on the training set
> being an adequate reference distribution."
> — §3, p. 962

The paper does say D-SOS is *reminiscent of* noninferiority tests:

> "This is reminiscent of noninferiority tests [Wellek, 2010], widely used in healthcare to
> determine if a new treatment is in fact not inferior to an older one."
> — §1, p. 959

But it is an analogy, not an identity. D-SOS does not take an equivalence margin, and its
null is about the weighted statistic, not about a pre-declared acceptable difference.
Recommended phrasing: "D-SOS is framed like a noninferiority test: the null is 'not
substantively worse', not 'equal'." Avoid: "D-SOS is an equivalence test with margin α."

### 5.3 The only `threshold` in the API is a WAUC cutoff for the Bayesian test

`bf_from_os()` and `bf_compare()` have a `threshold` argument:

> "Threshold for adverse shift. Defaults to 1 / 12, the asymptotic value of the test
> statistic when the two samples are drawn from the same distribution."
> — reference manual, `bf_from_os`

`bf_compare()` adds an "exchangeable threshold":

> "The latter calculates the threshold as the median weighted AUC (WAUC) after `n_pt`
> permutations assuming outlier scores are exchangeable. This is recommended for small
> samples."
> — reference manual, `bf_compare`

This is **not** a significance level and **not** a minimum meaningful difference. It is
the null value of the statistic (1/12 is the asymptotic null mean from Eq. 5). In code:

```r
adverse_prob <- 1 - stats::ecdf(posterior)(threshold)
bayes_factor <- adverse_prob / (1 - adverse_prob)
```

So `adverse_probability` is the posterior probability that WAUC exceeds the cutoff, and
`bayes_factor` is the posterior odds `p / (1 - p)` relative to that cutoff. The docs call
this a Bayes factor and cite Johnson (2005); the computation itself is posterior odds.

### 5.4 How "negligibility" is actually handled

Negligibility is handled by the **quadratic weights**, not by a threshold:

> "The weights in Equation (3) shift most of the mass from low to high-threshold regions.
> As a result, D-SOS is highly tolerant of negligible shifts associated with low scores, and
> conversely, it is attentive to the shifts associated with high scores."
> — §3, p. 961

Therefore, if a doc needs a sentence for "what counts as negligible?", the source-faithful
answer is: low-score shifts are down-weighted by `(F^{tr}(s))²`; there is no user-set
negligibility parameter. The choice of **score function** is the substantive knob:

> "`D-SOS` moves beyond tests of equal distributions and lets users specify which notions of
> outlyingness to probe. The choice of the score function plays a central role in
> formalizing what we mean by *worse*."
> — vignette

---

## 6. R API: parameters, result fields, and printed output

### 6.1 Exported functions (version 0.1.2)

| Function | Signature (with defaults) | Role |
|---|---|---|
| `pt_from_os` | `pt_from_os(os_train, os_test, n_pt = 2000)` | Permutation test from outlier scores |
| `pt_oob` | `pt_oob(x_train, x_test, scorer, n_pt = 2000)` | Permutation test with out-of-bag scores |
| `pt_refit` | `pt_refit(x_train, x_test, scorer, n_pt = 2000)` | Permutation test by refitting the scorer |
| `at_from_os` | `at_from_os(os_train, os_test)` | Asymptotic test from outlier scores |
| `at_oob` | `at_oob(x_train, x_test, scorer)` | Asymptotic test with out-of-bag scores |
| `bf_from_os` | `bf_from_os(os_train, os_test, n_pt = 4000, threshold = 1/12)` | Bayesian test from outlier scores |
| `bf_compare` | `bf_compare(os_train, os_test, threshold = 1/12, n_pt = 4000)` | Compares Bayesian and frequentist BFs |
| `wauc_from_os` | `wauc_from_os(os_train, os_test, weight = NULL)` | Computes the WAUC statistic only |
| `as_bf` | `as_bf(pvalue)` | Converts a one-sided p-value to a Bayes factor |
| `as_pvalue` | `as_pvalue(bf)` | Converts a Bayes factor to a p-value |

S3 methods: `plot.outlier.test`, `plot.outlier.bayes`, `print.outlier.test`,
`print.outlier.bayes`.

Naming conventions (from the reference manual and NEWS):

- `pt` = permutation test
- `at` = asymptotic test
- `oob` = out-of-bag
- `refit` = refit the scoring function at every permutation
- `from_os` = from outlier scores
- `wauc` = weighted AUC
- `bf` = Bayes factor

### 6.2 Result fields

`outlier.test` (returned by `pt_*` and `at_*`):

| Field | Meaning (verbatim from the reference manual) |
|---|---|
| `statistic` | "observed WAUC statistic" |
| `seq_mct` | "sequential Monte Carlo test, when applicable" |
| `p_value` | "p-value" |
| `outlier_scores` | "outlier scores from training and test set" (a list with `train` and `test`) |

`outlier.bayes` (returned by `bf_from_os`):

| Field | Meaning (verbatim) |
|---|---|
| `posterior` | "Posterior distribution of WAUC test statistic" |
| `threshold` | "WAUC threshold for adverse shift" |
| `adverse_probability` | "probability of adverse shift" |
| `bayes_factor` | "Bayes factor" |
| `outlier_scores` | "outlier scores from training and test set" |

`bf_compare` returns "A list of factors (BF) for 3 different test specifications":

| Field | Meaning (verbatim) |
|---|---|
| `frequentist` | "Frequentist BF." |
| `bayes_noperm` | "Bayestion BF test with asymptotic threshold." [sic] |
| `bayes_perm` | "Bayestion BF with exchangeable threshold." [sic] |

### 6.3 Argument names and semantics

- `os_train` — "Outlier scores in training (reference) set."
- `os_test` — "Outlier scores in test set."
- `x_train` — "Training (reference/validation) sample."
- `x_test` — "Test sample."
- `scorer` — "Function which returns a named list with outlier scores from the training and
  test sample. The first argument to `scorer` must be `x_train`; the second, `x_test`. The
  returned named list contains two elements: *train* and *test*, each of which is a vector
  of (outlier) scores."
- `n_pt` — "The number of permutations."
- `threshold` — "Threshold for adverse shift. Defaults to 1 / 12, the asymptotic value of
  the test statistic when the two samples are drawn from the same distribution."
- `weight` — "Numeric vector of weights of length `length(os_train) + length(os_test)`. The
  first `length(os_train)` weights belongs to the training set, the rest is for the test
  set. If `NULL`, the default, all weights are set to 1."

Note: `weight` is a pooled vector over train + test. It is not a harm label or group
weight. Its default is all ones; the D-SOS threshold weights are computed internally from
the training ECDF.

### 6.4 What does not exist in 0.1.2

- No `dsos()` function.
- No `dsos_test()` function.
- No `adverse_shift()` function (the term is "adverse shift", but it is not an exported
  function name in 0.1.2).
- No `alpha` argument.
- No `alternative` argument (the test is inherently one-sided).
- No `DSOS-SS` or `DSOS-CV` function. The paper describes DSOS-SS (sample splitting) and
  DSOS-CV (cross-validation), but the package exposes permutation (`pt_*`) and asymptotic
  (`at_*`, `at_oob`) variants only. `at_oob` is the closest to the paper's out-of-sample
  asymptotic approach; it does not split the data for you.
- No sample-splitting helper. The Notes tell the user to construct a fresh validation set
  manually.

Historical note: version 0.1.0 of `rbc-research/dsos` did have scoring-specific wrappers
(`od_pt`, `rue_pt`, `cp_pt`, `cp_ss`, `rd_pt`, `cp_at`) for isolation scores, resampling
uncertainty, class probabilities, sample splitting, and residuals. NEWS 0.1.2 says the
custom `score_*` functions were deleted and users now pass a `scorer` function. See §7.2.

### 6.5 Defaults differ from the paper

The paper says "The maximum number of permutations is set to R = 1000" (§5, p. 962).
The package defaults are `n_pt = 2000` for `pt_*` and `n_pt = 4000` for `bf_*`. If a doc
quotes the paper's 1000, do not present it as the package default.

---

## 7. Other language implementations

### 7.1 Python: `samesame.Dsos` (this repository)

The Python port in this repository documents D-SOS as:

> "Use `Dsos` when you have a measure linked to harm and want to check whether the group
> under review has moved into its high-value range. Higher values must mean more harm."
> — <https://vathymut.github.io/samesame/reference/dsos/>

> "| `statistic` | Tail-weighted AUC; this is not AUROC |"

> "The statistic integrates `TPR * (1 - FPR)^2` over the empirical ROC curve. It labels
> `source` as `0` and `target` as `1`. It gives more weight to separation at high scores.
> The permutation distribution permutes labels while keeping scores and weights fixed; its
> null assumes label exchangeability. A small p-value is evidence against that null, not
> proof of real-world harm."

> "`statistic` is between 0 and 1. It is not AUROC. Higher values mean stronger separation
> in the high-value tail: more of `target` falls above cutoffs that flag few `source`
> cases."

This is the source of the phrases **"tail-weighted AUC"**, **`source` / `target`**, and
**"harm"** as an explanatory noun. It is a port's vocabulary, not the R package's. If the
docs use it, say so explicitly (e.g. "the Python API calls these `source` and `target`; the
R package calls them the reference (training) sample and the test sample").

The Python formula `TPR * (1 - FPR)^2` is consistent with the paper's `w(s) = (F^{tr}(s))^2`
because `1 - FPR` at a threshold equals the training CDF at that threshold. It is a useful
implementation note, but it is not the R documentation's wording.

### 7.2 Historical R API (`rbc-research/dsos`, 0.1.0)

Man pages archived at <https://rdrr.io/github/rbc-research/dsos/man/>:

| Function | Title |
|---|---|
| `cp_at` | Dataset Shift via Class Probabilities |
| `cp_pt` | Dataset Shift via Class Probabilities |
| `cp_ss` | Dataset Shift via Class Probabilities |
| `od_pt` | Dataset Shift via Isolation Scores |
| `rd_pt` | Dataset Shift via Residuals |
| `rue_pt` | Dataset Shift via Resampling (Prediction) Uncertainty |
| `wauc_from_os` | Weighted AUC from Outlier Scores |

These names are useful for historical context but are not the current CRAN API.

### 7.3 Julia, Stata, and PyPI

I found **no** Julia or Stata implementation of D-SOS, and no PyPI package named `dsos`,
`dsos-test`, `pydsos`, or `adverse-shift` (all returned 404 on the PyPI JSON API on
2026-12-03). This is a "not found" result, not a proof of non-existence. The only
non-R implementation I could verify is the Python port in this repository.

---

## 8. Reusable glossary with exact quotes and URLs

Use these as the canonical phrasings. Quotations preserve the source wording; ellipses are
marked. Typos in the source are marked `[sic]`.

| Term / phrase | Verbatim wording | Source |
|---|---|---|
| adverse shift (definition) | "D-SOS holds that the new (test) sample is not substantively worse than the reference (training) sample, and not that the two are equal." | PMLR abstract, <https://proceedings.mlr.press/v180/kamulete22a.html> |
| no adverse shift (package description) | "Test for no adverse shift in two-sample comparison when we have a training set, the reference distribution, and a test set." | CRAN, <https://cran.r-project.org/web/packages/dsos/index.html> |
| worse off | "The method checks whether the test set, `x_test`, is worse off relative to this reference set." | Refman `at_oob`, <https://cran.r-project.org/web/packages/dsos/refman/dsos.html> |
| non-negligible adverse shift | "The goal of D-SOS is to detect non-negligible adverse shifts." | Paper §1, p. 959 |
| benign shift | "not all changes in distribution are a cause for concern – some changes are benign." | Paper §1; vignette |
| false alarm | "Statistical tests for dataset shift are susceptible to false alarms: they are sensitive to minor differences when there is in fact adequate sample coverage and predictive performance." | PMLR abstract |
| outlier score | "The key idea is to reduce observations to outlier scores and compare contamination rates at varying weighted thresholds." | PMLR abstract |
| contamination rate | "The proportion above the threshold s in dataset o is in effect the contamination rate C^o(s) = Pr(φ(x_i^o) ≥ s)." | Paper §3, p. 960 |
| weighted AUC (WAUC) | "a robust and powerful test statistic, the weighted AUC" | CRAN Description |
| WAUC (definition) | "The weighted area under the receiver operating characteristic curve (WAUC) is a robust statistic that is invariant to changes in levels so long as the underlying ranking is unaffected." | Paper §3, p. 961 |
| WAUC weights | "The D-SOS weights w are specified as w(s) = (F^{tr}(s))²." | Paper Eq. (3), p. 961 |
| tail weighting | "The weights in Equation (3) shift most of the mass from low to high-threshold regions." | Paper §3, p. 961 |
| tolerance of negligible shifts | "D-SOS is highly tolerant of negligible shifts associated with low scores, and conversely, it is attentive to the shifts associated with high scores." | Paper §3, p. 961 |
| rank-based statistic | "D-SOS constructs a test statistic based on the score ranks, not on the levels." | Paper §3, p. 961 |
| threshold-invariant | "The (W)AUC is also threshold-invariant, meaning that it averages (discriminative) performance over thresholds of varying importance." | Paper §3, p. 961 |
| adaptive weights | "These data-driven (adaptive) weights conform to the training (reference) distribution, relieving us of the burden of introducing additional hyperparameters." | Paper §3, p. 961 |
| null of no adverse shift | "The null of no adverse shift H₀^{ds} is that most instances in the test set are not worse than those in the training set." | Paper §3, p. 961 |
| alternative | "The alternative H₁^{ds} is that the test set contains more outliers than expected, if the training set is the reference distribution." | Paper §3, p. 961 |
| formal hypotheses | "H₀^{ds}: T₀ ≤ T \| H₀" against "H₁^{ds}: T₀ > T \| H₀" | Paper §3, p. 961 |
| exchangeable samples | "T \| H₀, the WAUC under the null of exchangeable samples." | Paper §3, p. 961 |
| noninferiority analogy | "This is reminiscent of noninferiority tests, widely used in healthcare to determine if a new treatment is in fact not inferior to an older one." | Paper §1, p. 959; vignette |
| no equivalence margin | "Firstly D-SOS does not need to specify the equivalence margin, the minimum meaningful difference needed to sound the alarm." | Paper §3, p. 962 |
| reference distribution | "the training set, the reference distribution" | CRAN Description |
| reference (training) sample | "the new (test) sample is not substantively worse than the reference (training) sample" | PMLR abstract |
| test set | "Outlier scores in test set." | Refman `os_test` |
| out-of-sample caveat | "The mismatch – in-sample versus out-of-sample scores – voids the test validity." | Refman Notes |
| p-value (formula) | "p-value = 1 − Pr(T ≤ T₀)" | Paper Algorithm 1, p. 963 |
| asymptotic null | "T \| H₀ ∼ N(1/12, σ(n^{tr}, n^{te}))" | Paper Eq. (5), p. 963 |
| s-value | "An s−value of k can be interpreted as seeing k independent coin flips with the same outcome – all heads or all tails – if the null is that of a fair coin." | Vignette |
| Bayes factor interpretation | "BF > 3 favors view that the test set is worse off than training." | `print.outlier.bayes`, `R/dsos-s3.R` |
| threshold for adverse shift | "Threshold for adverse shift. Defaults to 1 / 12, the asymptotic value of the test statistic when the two samples are drawn from the same distribution." | Refman `bf_from_os` |
| exchangeable threshold | "the median weighted AUC (WAUC) after `n_pt` permutations assuming outlier scores are exchangeable." | Refman `bf_compare` |
| D-SOS as wrapper | "D-SOS is a wrapper to turn outlier scores into a statistical test." | Paper §7, p. 965 |
| harmful / adverse shift | "testing for harmful or adverse shift" | Blog, <https://vathymut.org/posts/2023-01-03-are-you-ok/> |
| "Call me when it hurts" | "I chose the title 'Call me when it hurts' because it gets at the core of the Question ©." | Blog |
| "Are you OK?" | "Are you OK? Test for harmful (adverse) shift" | Blog title |

---

## 9. Source-quality notes and traps

These are things a doc writer should know before quoting.

1. **The CRAN Description cites the wrong arXiv paper.**
   The Description says "Technical details are in Kamulete, V. M. (2021)
   <doi:10.48550/arXiv.1908.04000>". That DOI resolves to *Anomaly Detection in High
   Dimensional Data* by Talagala, Hyndman, and Smith-Miles, which is unrelated. The correct
   preprint is **arXiv:2107.02990** (<https://arxiv.org/abs/2107.02990>), and the
   proceedings version is PMLR 180:959–968. Do not propagate the 1908.04000 DOI.

2. **The paper is 2022, but some package docs say 2021.**
   The reference manual's `wauc_from_os` Description cites "Kamulete, V. M. (2021)"; the
   References section of the same page cites the 2022 PMLR paper. Use 2022 for the UAI
   paper; 2021 is the arXiv preprint year.

3. **Two typos are in the published reference manual.** `at_from_os` says "takes the
   training set, `x_train` as the as the reference" [sic]; the Notes say "indepedent"
   [sic]. Quote with `[sic]` or paraphrase.

4. **`print.outlier.test` calls a tail probability the "Alternative hypothesis".**
   The printed line is `Alternative hypothesis: Pr(WAUC >= x)`. That is a probability, not
   the formal H₁ (`T₀ > T | H₀`). Do not copy the print label as a definition.

5. **The package's `n_pt` defaults are not the paper's R = 1000.** Package defaults are
   2000 (`pt_*`) and 4000 (`bf_*`). The paper's 1000 is an experimental setting.

6. **DSOS-SS and DSOS-CV are paper variants, not exported functions.** The current package
   has permutation and asymptotic variants; there is no sample-splitting or
   cross-validation wrapper. `at_oob` is not a split-sample function; it assumes the
   user's scores are already out-of-sample.

7. **`bayes_factor` is computed as posterior odds.** In `bf_from_os`,
   `adverse_probability = 1 - ecdf(posterior)(threshold)` and
   `bayes_factor = adverse_probability / (1 - adverse_probability)`. The documentation
   calls this a Bayes factor and cites Johnson (2005). If precision matters, describe it
   as posterior odds relative to the WAUC cutoff, and note the doc's label.

8. **`bf_compare` has a typo in its Value section.** It says "Bayestion BF" [sic] for
   `bayes_noperm` and `bayes_perm`. The actual returned names are `frequentist`,
   `bayes_noperm`, `bayes_perm`.

9. **"Target" is overloaded in ML.** The R package avoids it; it says "test set". If the
   Python port's `target` is used in docs, define it once as "the sample under review" and
   do not let it collide with the supervised-learning target label.

10. **"Harm" is explanatory, not operational.** The R package has no harm variable. The
    Python port uses `harm` as a result-object name in examples and says "a measure linked
    to harm". If docs use "harm", tie it to the score direction ("higher is worse") and
    say it is a framing device, not an input column.

---

## 10. Sources

Primary:

1. CRAN package page, `dsos` 0.1.2 — <https://cran.r-project.org/web/packages/dsos/index.html>
2. CRAN reference manual — <https://cran.r-project.org/web/packages/dsos/refman/dsos.html>
3. CRAN reference manual PDF — <https://cran.r-project.org/web/packages/dsos/dsos.pdf>
4. Package source tarball (used for `R/` internals and exact print strings) —
   <https://cran.r-project.org/src/contrib/dsos_0.1.2.tar.gz>
5. Vignette: *A 10-minute Crash Course* —
   <https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html>
6. Vignette: *Bring Your Own Scores* —
   <https://cran.r-project.org/web/packages/dsos/vignettes/diy-score.html>
7. Kamulete, V. M. (2022). "Test for non-negligible adverse shifts." *UAI 2022*, PMLR
   180:959–968 — <https://proceedings.mlr.press/v180/kamulete22a.html>
8. Paper PDF — <https://proceedings.mlr.press/v180/kamulete22a/kamulete22a.pdf>
9. Supplementary material —
   <https://proceedings.mlr.press/v180/kamulete22a/kamulete22a-supp.pdf>
10. arXiv:2107.02990 (v4, 2022-08-08) — <https://arxiv.org/abs/2107.02990>
11. arXiv HTML v4 — <https://arxiv.org/html/2107.02990v4>
12. OpenReview forum (paper page) — <https://openreview.net/forum?id=S5UG2BLi9xc>
13. Author blog: *Are you OK? Test for harmful (adverse) shift* —
    <https://vathymut.org/posts/2023-01-03-are-you-ok/>
14. Author blog index — <https://vathymut.org/>
15. `vathymut/dsos` GitHub repository — <https://github.com/vathymut/dsos>
16. `rbc-research/dsos` archived repository — <https://github.com/rbc-research/dsos>
17. pkgdown reference index — <https://vathymut.github.io/dsos/reference/index.html>
18. useR! 2022 talk, "Call me when it hurts" —
    <https://youtu.be/TALE9JUir8Q?t=26>

Other implementations / historical:

19. Python port `samesame.Dsos` — <https://vathymut.github.io/samesame/reference/dsos/>
20. Historical R API index (`rbc-research/dsos` 0.1.0) —
    <https://rdrr.io/github/rbc-research/dsos/man/>

Negative checks:

21. PyPI JSON API returned 404 for `dsos`, `dsos-test`, `pydsos`, and `adverse-shift` on
    2026-12-03. No Julia or Stata implementation was found.
