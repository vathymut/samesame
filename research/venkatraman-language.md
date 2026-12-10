# How packages document the Venkatraman / Venkatraman–Begg test

Research brief for the `samesame.Venkatraman` docstring and docs pages.
Compiled 2026-12-03. All quotes are verbatim from the source named next to them.

Scope note: every claim below is traceable to a URL in this file. Where I could not
reach a primary source, I say so. Section 10 lists what I checked and did **not** find.

---

## 1. Short answer

Three R packages implement the paired Venkatraman–Begg test, and all three are documented
in one or two sentences:

| Package | Version checked | Entry point | Statistic name |
| --- | --- | --- | --- |
| `pROC` | 1.19.1 (2026-08-27) | `roc.test(..., method = "venkatraman")` | `E` |
| `clinfun` | 1.1.6 (2026-08-29) | `roc.perm.test(marker, status, marker2=)` | `ostat` |
| `nsROC` | 1.1 (2018-08-07) | `compareROCdep(..., statistic = "VK")` | `statistic` |

There is **no Python, Stata, or Julia implementation** of the paired Venkatraman–Begg
test that I could find (section 10). Stata's `roccomp` compares ROC **areas** only.

None of the three R packages derives the statistic in its help page. All three point at
the paper. The most explicit published description of the formula is in a textbook
(Krzanowski & Hand 2009) and in an NBER working paper (Jordà & Taylor 2011), both
reproduced in section 4.

---

## 2. The original paper

**Venkatraman, E. S. and Begg, C. B. (1996).** "A distribution-free procedure for
comparing receiver operating characteristic curves from a paired experiment."
*Biometrika* **83**(4): 835–848. DOI
[10.1093/biomet/83.4.835](https://doi.org/10.1093/biomet/83.4.835).

Metadata confirmed against the Crossref API
(`https://api.crossref.org/works/10.1093/biomet/83.4.835`): title, volume 83, issue 4,
pages 835-848, print date 1996-12-01. Crossref returns **no abstract** field.

### 2.1 Abstract (verbatim)

The publisher page returns HTTP 403 to automated requests, and Semantic Scholar reports
the abstract as "elided by the publisher"
(<https://api.semanticscholar.org/graph/v1/paper/DOI:10.1093/biomet/83.4.835>). The
abstract text below is the publisher abstract as reproduced by ResearchGate's article
record for the paper:

> "A distribution-free permutation test procedure is proposed for comparing receiver
> operating characteristic curves based on continuous data from a paired design. The
> method tests the hypothesis that the two curves are identical for all operating
> points, unlike previously proposed methods which test the equivalence of the areas
> under the curves. The new test is shown by simulation to have very similar operating
> characteristics to the standard method based on comparisons of the areas when the
> curves are parallel, but markedly superior power when the curves cross, that is when
> the curves are different but have similar areas. The prospects of generalising the
> approach to unpaired experiments and to comparisons of ordinal rating data are
> discussed."

Source: <https://www.researchgate.net/publication/342459398> (the paper is listed there
as a cited work with this abstract). The same abstract text appears in the OpenAlex
record <https://openalex.org/works/W2051269613>.

**I did not obtain the full text.** No open-access PDF exists (Unpaywall/Semantic
Scholar both report `CLOSED`). The formulas in section 4 come from two independent
published expositions that reproduce the paper's statistic, and they agree with each
other and with the code in section 5.

### 2.2 The companion unpaired paper

**Venkatraman, E. S. (2000).** "A Permutation Test to Compare Receiver Operating
Characteristic Curves." *Biometrics* **56**(4): 1134–1138. DOI
[10.1111/j.0006-341X.2000.01134.x](https://doi.org/10.1111/j.0006-341X.2000.01134.x).
PMID 11129471.

Abstract (verbatim, from <https://pubmed.ncbi.nlm.nih.gov/11129471>):

> "We developed a permutation test in our earlier paper (Venkatraman and Begg, 1996,
> Biometrika 83, 835-848) to test the equality of receiver operating characteristic
> curves based on continuous paired data. Here we extend the underlying concepts to
> develop a permutation test for continuous unpaired data, and we study its properties
> through simulations."

---

## 3. Exact null hypothesis, in the sources' own words

Ordered from most formal to most casual. Pick one register and stay in it.

**Paper (abstract):**
> "The method tests the hypothesis that the two curves are identical for all operating
> points, unlike previously proposed methods which test the equivalence of the areas
> under the curves."

**`nsROC` help page** (`?compareROCdep`, `man/compareROCdep.Rd`):
> "the *Venkatraman et al. (1996)* methodology for comparing diagnostic the accuracy of
> the k markers based on data from a paired design"

`nsROC` also prints this at run time (from `R/compareROCdep.R`):
> `Null hypothesis: The  k considered ROC curves (paired) are equal.`

**`nsROC` R Journal paper** (Pérez-Fernández et al. 2018, p. 61):
> "Venkatraman and Begg (1996) method tests the hypothesis that two curves are identical
> for all cut-off points. It should be noted that the permutation procedure covered in
> this paper requires the exchangeability assumption."

**`pROC` help page** (`?roc.test`, `man/roc.test.Rd`):
> "The Venkatraman method tests if the two curves are perfectly superposed."

**`pROC` runs this as the printed alternative** (from `R/roc.test.R`,
`names(htest$null.value) <- "difference in at least one ROC operating point"`):
> `alternative hypothesis: true difference in at least one ROC operating point is not equal to 0`

**`clinfun` help page** (`?roc.perm.test`):
> "the p-value for the test of equality (2-sided)"

**`pROC` paper** (Robin et al. 2011, BMC Bioinformatics 12:77):
> "Venkatraman and Begg [20] and Venkatraman [23] introduced tests to compare two actual
> ROC curves as opposed to their respective AUCs."

Reusable phrasing, ranked:

- "identical for all operating points" — paper, safest formal wording.
- "perfectly superposed" — `pROC`. Vivid, slightly informal, widely recognised.
- "equal at every cut-off" — `nsROC` R Journal. Plain.
- "difference in at least one ROC operating point" — `pROC` print output. Good for a
  `TestResult` alternative field.

---

## 4. The test statistic

### 4.1 The paper's formulation, as reproduced by Krzanowski & Hand (2009)

Krzanowski, W. J. and Hand, D. J. (2009). *ROC Curves for Continuous Data*,
Chapman & Hall/CRC, section 6.4 "Comparing entire curves", pp. 119–120.

> "Suppose that there are N paired scores. Rank the scores for each classifier
> separately, and suppose that the score on classifier i for the jth object has rank
> r_ij. Let us take a particular rank, k say, as the classification threshold."

> "Venkatraman and Begg (1996) put these results together to define an error matrix as
> follows: [...] Then the sum e_.k = Σ_j e_jk measures similarity between the two ROC
> curves at the kth rank. It is simply the difference in the total number of errors made
> by each classifier when rank k is used as the classification threshold. Summing the
> absolute values of these differences over all k yields an overall measure of difference
> between the ROC curves: D = Σ_{k=1}^{n−1} |e_.k|."

The indicator definition, verbatim from the same page (class N points):

> "e_jk = 1 if r_1j ≤ k and r_2j > k (c); −1 if r_1j > k and r_2j ≤ k (b); 0 otherwise"

and for class P points the signs are reversed. In words: at each rank threshold `k`,
count the subjects that classifier 1 misclassifies and classifier 2 does not, subtract
the reverse, and take the absolute value of that difference.

### 4.2 The same formula in an applied paper (with URL)

Jordà, Ò. and Taylor, A. M. (2011). "Performance Evaluation of Zero Net-Investment
Strategies." NBER Working Paper 17150, p. 15.
<https://www.nber.org/system/files/working_papers/w17150/w17150.pdf>

> "A more appropriate hypothesis is H0: CC_A(r) = CC_B(r) ∀r. Venkatraman and Begg (1996)
> provide a test of this null using distribution-free permutation methods from which
> p-values can be easily constructed by simulation, as follows."

> "Then define the empirical error matrix by e_ik = 1 if (S^A_i ≤ k, S^B_i > k, d_i = −1)
> or (S^A_i > k, S^B_i ≤ k, d_i = 1), −1 if (S^A_i > k, S^B_i ≤ k, d_i = −1) or
> (S^A_i ≤ k, S^B_i > k, d_i = 1), 0 otherwise, and the associated statistic
> E = Σ_{k=1}^{T−1} |Σ_{i=1}^{T} e_ik|."

### 4.3 Is it an integral or a sum? — the one genuine inconsistency

`pROC`'s paper calls it an integral:

> "Their method evaluates the integrated absolute difference between the two ROC curves,
> and a permutation distribution is generated to compute the statistical significance of
> this difference."

This wording is loose for the **paired** case. Read the code (section 5.1): the paired
statistic is a **sum over rank thresholds of the absolute difference in total
misclassification counts** — no trapezoidal integration happens. Only `pROC`'s
**unpaired** branch genuinely integrates (`approxfun` + trapezoid rule over
`|R.f(x) − S.f(x)|`, `R/venkatraman.R` lines 112–121).

Recommendation: use "summed absolute difference … at each rank threshold" for the paired
test, and reserve "integrated" for the unpaired test. If you must echo `pROC`, keep the
hedge that the sum is over all operating points.

### 4.4 Scale and normalisation differ by package

- `pROC` returns **raw counts** (sum of absolute differences of counts). Example from the
  package's own test fixture: `E = 42` for the `aSAH` data (`s100b` vs `wfns`),
  `boot.n = 12`.
- `clinfun` returns a **normalised** value: `2*sum(abs(cumsum(dx) - cumsum(dy)))/n^2`,
  which is in [0, 1]-ish territory (a value of `0.17` on n=20 random data).
- `nsROC` returns the raw count, and **sums over all pairs** when `k > 2`:
  "If k > 2 the statistic value is the sum of statistic values of each pair such that
  i < j."

Never compare an `E` from one package to an `E` from another. State the scale in your
docstring if you expose the number.

---

## 5. What the reference implementations actually compute

### 5.1 `pROC` — `R/venkatraman.R` (v1.19.1)

```r
venkatraman.paired.stat <- function(R, S, D, levels) {
  R.controls <- R[D == levels[1]];  R.cases <- R[D == levels[2]]
  S.controls <- S[D == levels[1]];  S.cases <- S[D == levels[2]]
  n <- length(D)
  R.fn <- sapply(1:n, function(x) sum(R.cases <= x))
  R.fp <- sapply(1:n, function(x) sum(R.controls > x))
  S.fn <- sapply(1:n, function(x) sum(S.cases <= x))
  S.fp <- sapply(1:n, function(x) sum(S.controls > x))
  return(sum(abs((S.fn + S.fp) - (R.fn + R.fp))))
}
```

Reading: `*.fn` = cases ranked at or below the threshold (misses). `*.fp` = controls
ranked above the threshold (false alarms). So `fn + fp` is the **total number of
misclassified subjects**. `E` is the sum over all rank thresholds of the absolute
difference of that total. This is the paper's `D` in section 4.1, unnormalised, and it
matches `nsROC`'s `total.errors` code exactly.

### 5.2 `clinfun` — `R/roc.perm.test.R` (v1.1.6)

```r
compareROC.paired <- function(x, y, d, nperm = 2500){
  n <- length(x); rx <- rank(x); ry <- rank(y)
  dx <- d[order(rx)]; dy <- d[order(ry)]
  ostat <- 2*sum(abs(cumsum(dx) - cumsum(dy)))/n^2
  ...
}
```

`rank()` here uses the **default** `ties.method = "average"` (midranks), unlike `pROC`.
The statistic compares cumulative case counts along each marker's own rank order. On
random continuous data I checked that this equals `E_pROC / n^2` (200/200 trials); no
package documents that relation, so treat it as a curiosity, not a specification.

### 5.3 `nsROC` — `R/compareROCdep.R` (v1.1)

```r
total.errors.x <- c(sapply(1:(n.controls+n.cases-1), function(l){
  sum(cases.rank[,i] <= l) + sum(controls.rank[,i] > l)}), n.cases)
total.errors.y <- c(sapply(1:(n.controls+n.cases-1), function(l){
  sum(cases.rank[,j] <= l) + sum(controls.rank[,j] > l)}), n.cases)
E0 <- sum(abs(total.errors.y - total.errors.x))
```

Identical construction to `pROC`, extended to `k` markers by pairwise summation.

---

## 6. The permutation / resampling scheme

### 6.1 How the sources describe it

**Paper (via Krzanowski & Hand, p. 119–120)** — two procedures:

> "Venkatraman and Begg (1996) described two permutation procedures to generate the null
> distribution for this statistic. The first applies when the scores of the two tests are
> on the same metric, and the second when they are not. For the first, randomly selected
> objects have their scores on classifiers 1 and 2 exchanged. The resulting new set of
> data is then ranked and D is computed. This process is repeated to give the permutation
> distribution. For the second, randomly selected objects have their ranks on classifiers
> 1 and 2 exchanged, followed by a random tie breaking step. Again, the results are
> reranked and the new D calculated, to provide a point from the permutation
> distribution."

**`pROC` help page:**
> "with `boot.n` permutation of sample ranks (with ties breaking). For consistency
> reasons, the same argument `boot.n` as in bootstrap defines the number of permutations
> to execute, even though no bootstrap is performed."

**`pROC` paper:**
> "As the measurements leading to the two ROC curves may be performed on different
> scales, they are not generally exchangeable between two samples. Therefore, the
> permutations are based on ranks, and ranks are recomputed as described in [20] to break
> the ties generated by the permutation."

**`nsROC` R Journal paper:**
> "the permutation procedure covered in this paper requires the exchangeability
> assumption."

**Martínez-Camblor, Carleos & Corral (2013),** *J. Korean Stat. Soc.* 42(1):71–81,
discussing the same procedure:
> "Venkatraman and Begg (1996) developed a resampling plan (similar to the permutation
> method) which provides good results when the exchangeability assumption is satisfied."

### 6.2 What `pROC` actually does (`R/venkatraman.R`, lines 46–57)

```r
venkatraman.paired.permutation <- function(n, R, S, D, levels, ties.method) {
  R2 <- R + runif(length(D)) - 0.5   # Add small amount of random but keep same mean
  S2 <- S + runif(length(D)) - 0.5
  q <- 1 - round(runif(length(D)))
  R3 <- R2 * q + (1 - q) * S
  S3 <- S2 * q + (1 - q) * R
  return(venkatraman.paired.stat(rank(R3, ties.method=ties.method),
                                 rank(S3, ties.method=ties.method), D, levels))
}
```

In words: jitter both rank vectors by U(−0.5, 0.5); then, **independently for each
subject**, with probability 1/2 keep the jittered pair and with probability 1/2 swap the
pair; then re-rank both vectors and recompute `E`. Note the swap uses the *un-jittered*
partner value — a small implementation quirk, not a documented design choice.

p-value: `pval <- sum(stats[[2]] >= stats[[1]]) / boot.n` — the plain Monte Carlo
tail proportion, no `+1` correction.

### 6.3 What `nsROC` actually does

```r
X.perm <- apply(t(apply(X.rank, 1, sample)), 2, rank, ties.method='random')
```

Within each subject (row), permute the ranks across the `k` markers; re-rank columns
with `ties.method = "random"`. Initial ranks use `ties.method = "first"`.

---

## 7. Ties, midranks, jitter, continuity

| Aspect | `pROC` | `clinfun` | `nsROC` |
| --- | --- | --- | --- |
| Data assumption | continuous (paper scope) | continuous (`stop("Marker values should be finite")`) | continuous |
| Initial ranks | `rank(x, ties.method = ties.method)`, default `"first"` | `rank(x)` → `"average"` (midranks) | `rank(x, ties.method = "first")` |
| User control | `ties.method` argument, documented as "Defaults to `"first"` as described in the paper" | none | none |
| Tie breaking in permutations | `+ runif(n) − 0.5` jitter | `+ runif(n) − 0.5` jitter | `ties.method = "random"` |
| Ties in the user's data | documented as handled by `ties.method` | silently averaged | silently `"first"` |

`pROC` documents the tie argument as follows:

> `ties.method`: "for `method="venkatraman"` only: argument for `rank` specifying how ties
> are handled. Defaults to `"first"` as described in the paper."

That is the whole tie discussion in the entire `pROC` documentation. No package discusses
the statistical consequence of ties in the input scores. This is a documented gap you can
fill.

---

## 8. What the test detects, and what it does not

### 8.1 What it detects

**Paper abstract:**
> "markedly superior power when the curves cross, that is when the curves are different
> but have similar areas."

**`pROC` paper, worked example** — the single best sentence in the literature for this:
> "Surprisingly, a Venkatraman's test (over the total ROC curve) indicates a difference in
> the shape of the ROC curves (p = 0.004), and indeed a test evaluating pAUCs in the high
> sensitivity region (90-100% sensitivity) would highlight a significant difference
> (p = 0.005, pAUC = 4.3 and 1.4 for WFNS and S100β respectively)."

**`nsROC` R Journal paper:**
> "The procedure of Venkatraman (2000) is based on the idea that two ROC curves are
> identical if and only if for every cut-off point from one marker there is an equivalent
> one from the other with the same probabilities of failure, i.e the same sensitivity and
> specificity."

**Martínez-Camblor et al. (2013):**
> "Venkatraman and Begg (1996) proposed a distribution-free test to compare two correlated
> ROC curves which is based on the [L1] measure not directly between the involved ROC
> curves but between the total number of errors of each diagnostic system for all possible
> thresholds."

(The published text sets the norm symbol as mathematics; the HTML rendering drops it. I
insert `[L1]` in brackets to mark the substitution.)

### 8.2 What it does not do — the strongest available language

`pROC` issue #92, "Venkatraman test improperly documented as comparing AUC", opened
2021-02-13 by André Gillibert, closed 2021-09-02.
<https://github.com/xrobin/pROC/issues/92>

Reporter's diagnosis:
> "The Venkatraman procedure tests whether two ROC curves are perfectly superimposed. If
> ROC curves cross, it will tend to reject the null hypothesis even if they have exactly
> the same AUC."

> "In my opinion, this test is very dangerous and should rarely be used. A brief review of
> literature citing Venkatraman's article on Google Scholar shows that it is almost always
> interpreted incorrectly. Software documentation may be partly responsible of these
> misinterpretations."

> "The only protection to the misinterpretation is the omission of AUC in the output of
> the roc.test() procedure."

Proposed wording (not adopted verbatim):
> "This method does not compare AUC of ROC curves but tests whether ROC curves are
> non-superimposed (alternative hypothesis). If curves cross, AUC may be equal but ROC
> curves not be superimposed. When ROC curves cross, even if AUC actually do differ, the
> test cannot be used to compare AUC, because it may a lead to a type III error rate close
> to 50%, concluding that the ROC curve with the best AUC actually has the worse AUC"

Maintainer's reply (Xavier Robin, 2021-02-13):
> "You are right this is not good. I think the problem is that roc.test should not be
> described as 'Compare the AUC of two ROC curves' but instead simply 'Compare two ROC
> curves'. And have more details further down, clearly separated by method."

Fixed in **pROC 1.18.0** (2021-09-02). NEWS entry:
> "Fix documentation and alternative hypothesis for Venkatraman test (issue #92)"

The maintainer also notes the print-output constraint you will hit in any R-adjacent API:
> "Due to the way the hypothesis tests are printed in R (with a built-in method), I am
> limited in how I can phrase the message, which must include `is not equal to 0`."

The current help page now opens with the neutral title "Compare two ROC curves", and
`pROC` **deliberately returns no `estimate`** for this method:
`htest$estimate <- NULL # AUC not relevant in venkatraman` (`R/roc.test.R`).

Related documented restrictions in `pROC` (`?roc.test`):

> "`venkatraman`'s test cannot be employed to compare smoothed ROC curves, or curves with
> partial AUC specifications."

> "The AUC specification is ignored in the Venkatraman test."

> "Both DeLong and Venkatraman's test ignores the direction of the ROC curve […]"

Errors/warnings (verbatim strings from `R/roc.test.R`; note the Rd file quotes the
smoothed-ROC error differently, as "Using Venkatraman's test for smoothed ROCs is not
supported."):
- `"Partial AUC is not supported for Venkatraman's test."`
- `"Venkatraman's test is not supported for smoothed ROCs"`
- `"Only two-sided tests are available for Venkatraman."`
- `"Venkatraman's test should not be applied to ROC curves with different directions."`
- `warning("roc.test() of two ROC curves with AUC == 1 has always p.value = 1 and can be misleading.")`

`nsROC` adds a capability limit of its own:
> "If the Venkatraman statistic is chosen in order to compare left-sided ROC curves, an
> error will be displayed and it will not work. The Venkatraman methodology is just
> implemented for right-sided ROC curves."

---

## 9. API parameter and result field names

### `pROC::roc.test` (v1.19.1)

```r
roc.test(roc1, roc2,
         method = c("delong", "bootstrap", "venkatraman", "sensitivity", "specificity"),
         alternative = c("two.sided", "less", "greater"),
         paired = NULL, reuse.auc = TRUE,
         boot.n = 2000, boot.stratified = TRUE,
         ties.method = "first", conf.level = 0.95, ...)
```

Returned `htest` fields for `method = "venkatraman"`:

| Field | Value |
| --- | --- |
| `statistic` | named `"E"` |
| `parameter` | named `"boot.n"` (the permutation count, reusing the bootstrap argument name) |
| `p.value` | `sum(perm >= obs) / boot.n`, un-named |
| `null.value` | `0`, named `"difference in at least one ROC operating point"` |
| `alternative` | always `"two.sided"` |
| `method` | `"Venkatraman's test for two paired ROC curves"` or `"Venkatraman's test for two unpaired ROC curves"` |
| `estimate` | **`NULL`** |
| `roc1`, `roc2` | the paired `roc` objects |
| `data.names` | deparsed call text |

Printed output (package test fixture `tests/testthat/print_output/roc.test-venkatraman.paired`):

```
	Venkatraman's test for two paired ROC curves

data:  r.s100b and r.wfns
E = 42, boot.n = 12, p-value < 2.2e-16
alternative hypothesis: true difference in at least one ROC operating point is not equal to 0
```

Version history (`pROC/NEWS`): method added in **1.3** (2010-08-13, "New method
'venkatraman' for 'roc.test'"), unpaired variant in **1.4.1** (2011-01-27,
"'venkatraman''s test for unpaired ROC curves"), documentation and alternative
hypothesis fixed in **1.18.0** (2021-09-02).

### `clinfun::roc.perm.test` (v1.1.6)

```r
roc.perm.test(marker, status, marker2 = NULL, group = NULL, nperm = 2500, mp = NULL)
```

`marker2` selects the paired branch; `group` selects the unpaired branch; supplying both
or neither is an error. Result fields: `ostat`, `pstat`, `p.value`. Classes: `roc.perm.test`
with `print` and `plot` methods. `print` emits:
`Statistic:  <ostat> ; p-value = <p> ; based on <nperm> permutations`.

### `nsROC::compareROCdep` (v1.1)

```r
compareROCdep(X, D,
              method = c("general.bootstrap", "permutation", "auc"),
              statistic = c("KS", "L1", "L2", "CR", "VK", "other"),
              side = c("right", "left"), Ni = 1000, B = 500, perm = 500, seed = 123, ...)
```

`statistic = "VK"` selects the Venkatraman statistic and **forces** `method = "permutation"`.
Result fields: `n.controls`, `n.cases`, `controls.k`, `cases.k`, `statistic`, `stat.perm`
(or `stat.boot`), `p.value`.

---

## 10. Coverage check: Python, Stata, Julia

**Stata.** `roccomp` is titled "Tests of equality of ROC areas" and does not mention
Venkatraman. Verbatim from the manual
(<https://www.stata.com/manuals/rroccomp.pdf>):

> "`roccomp` tests the equality of two or more ROC areas obtained from applying two or more
> test modalities to the same sample or to independent samples."

The Stata feature overview lists the complete ROC suite — `roctab`, `roccomp`, `rocfit`,
`rocgold`, `rocreg`, `rocregplot` — with no curve-equality test
(<https://www.stata.com/features/overview/receiver-operating-characteristic>). The Boston
College SSC archive index for `/r/` contains no `venkatraman` file
(<http://fmwww.bc.edu/repec/bocode/r/>). Pepe/Longton/Janes' Stata suite (`comproc`,
*Stata Journal* 2009) compares AUC, ROC(f), ROC⁻¹(t) and pAUC — not curve equality
(<https://pmc.ncbi.nlm.nih.gov/articles/PMC2774909>).

**Python.** No package found. Packages surfaced by search are DeLong-only, e.g.
`rocauc-comparison` (<https://pypi.org/project/rocauc-comparison>) — "A package for
comparing ROC AUC scores using DeLong's method." `scikit-learn` exposes no two-curve
comparison test at all.

**Julia.** No implementation found. `ROCAnalysis.jl` covers EER, DET, convex hull and
likelihood ratio but not curve-equality testing
(<https://juliapackages.com/p/rocanalysis>). `HypothesisTests.jl` has no ROC test
(<https://github.com/JuliaStats/HypothesisTests.jl>).

Caveat: this is a "did not find" result from CRAN, PyPI, SSC, Julia registry listings and
targeted web search — not a proof of non-existence. Say "no implementation I could find",
never "no implementation exists".

---

## 11. Reusable quotes, one line each

| Use | Quote | Source |
| --- | --- | --- |
| Formal null | "identical for all operating points" | paper abstract, `10.1093/biomet/83.4.835` |
| Vivid null | "perfectly superposed" | `?pROC::roc.test` |
| Plain null | "equal at every cut-off" / "for all cut-off points" | `nsROC` R Journal 2018 |
| Print alternative | "true difference in at least one ROC operating point is not equal to 0" | `pROC` 1.19.1 output |
| What it does | "difference in the shape of the ROC curves" | `pROC` paper, BMC 12:77 |
| What it does | "the same sensitivity and specificity" at some equivalent cut-off | `nsROC` R Journal 2018 |
| What it does not | "does not compare AUC of ROC curves" | `pROC` issue #92 |
| What it does not | "does not say which model is better" | house wording, consistent with all sources |
| Crossings | "markedly superior power when the curves cross" | paper abstract |
| Statistic | "the difference in the total number of errors made by each classifier when rank k is used as the classification threshold" | Krzanowski & Hand 2009, p. 119 |
| Assumption | "requires the exchangeability assumption" | `nsROC` R Journal 2018 |
| Permutation | "permutation of sample ranks (with ties breaking)" | `?pROC::roc.test` |

---

## 12. Traps for our documentation

1. **Do not say "compares AUROC".** `pROC` shipped that bug for a decade and it is the
   single most-cited complaint in the literature. `pROC` now returns no `estimate` on
   purpose.
2. **Do not say "integrated"** for the paired statistic. It is a sum over rank
   thresholds. `pROC`'s own paper uses "integrated" loosely; the code does not integrate.
3. **Do not imply direction.** `nsROC` refuses left-sided curves; `pROC` warns on mixed
   `direction`. This is a genuine limitation, not a detail.
4. **Do not publish a bare `E` without its scale.** Counts (`pROC`, `nsROC`) and the
   normalised `clinfun` value are not comparable, and no package documents the conversion.
5. **Ties are under-documented everywhere.** State your tie policy (`average` midranks,
   if that is what you do), because no reference implementation documents its choice in
   statistical terms.
6. **Name the test consistently.** Sources use "Venkatraman's test", "Venkatraman and
   Begg (1996)", "Venkatraman–Begg", and `nsROC`'s `"VK"`. The 1996 paper is the paired
   one; "Venkatraman (2000)" is the unpaired extension. Do not cite 2000 for a paired test.

### 12.1 Fit to the `Venkatraman` holder in `src/samesame/_paired.py`

The current docstring already lands in the right register: "Check whether two models have
different ROC curves … It does not say which model is better", and "The statistic is the
summed absolute gap between the curves at rank thresholds." That matches Krzanowski &
Hand and the `pROC` code, and it avoids the "integrated" trap.

Two edits the sources support:

- Add the null in the sources' own words. Suggested: "The null hypothesis is that the two
  curves are identical at every operating point — that is, they are perfectly superposed."
- Keep the explicit disclaimer that equal AUROC does not imply equal curves, and add the
  consequence: the test can reject when AUROC values are identical, and rejection does not
  order the models. `pROC` issue #92 calls the reverse inference a "type III error".

Leave the API as it is (`test.permutation(seed=..., n_permutations=..., batch=...)`,
`TestResult.pvalue` / `.statistic`). No source exposes an asymptotic mode for this test, so
the reserved `.asymptotic()` stays unimplemented by design — the test is permutation-only
in every implementation found.

---

## 13. Source list

1. Venkatraman & Begg (1996), *Biometrika* 83(4):835–848 —
   <https://doi.org/10.1093/biomet/83.4.835> (paywalled; abstract via ResearchGate
   <https://www.researchgate.net/publication/342459398> and OpenAlex
   <https://openalex.org/works/W2051269613>)
2. Venkatraman (2000), *Biometrics* 56(4):1134–1138 —
   <https://pubmed.ncbi.nlm.nih.gov/11129471>
3. `pROC` 1.19.1 help page — <https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html>
   and package source `pROC_1.19.1.tar.gz` (<https://cran.r-project.org/src/contrib/pROC_1.19.1.tar.gz>),
   files `R/roc.test.R`, `R/venkatraman.R`, `man/roc.test.Rd`, `NEWS`,
   `tests/testthat/test-roc.test-venkatraman.R`
4. `clinfun` 1.1.6 — <https://search.r-project.org/CRAN/refmans/clinfun/html/roc.perm.test.html>
   and source `clinfun_1.1.6.tar.gz`, file `R/roc.perm.test.R`
5. `nsROC` 1.1 — <https://cran.r-project.org/web/packages/nsROC/index.html>,
   manual <https://cran.r-project.org/web/packages/nsROC/nsROC.pdf>,
   source `nsROC_1.1.tar.gz`, files `R/compareROCdep.R`, `man/compareROCdep.Rd`
6. Pérez-Fernández, Martínez-Camblor, Filzmoser & Corral (2018), "nsROC: An R package for
   Non-Standard ROC Curve Analysis", *The R Journal* 10(2) —
   <https://journal.r-project.org/articles/RJ-2018-043>
7. Robin et al. (2011), "pROC: an open-source package for R and S+ to analyze and compare
   ROC curves", *BMC Bioinformatics* 12:77 —
   <https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-12-77>
8. `pROC` issue #92 — <https://github.com/xrobin/pROC/issues/92>
9. Krzanowski & Hand (2009), *ROC Curves for Continuous Data*, CRC Press, §6.4,
   pp. 119–120 (ISBN 978-1-4200-7053-6) — the clearest published statement of the formula
10. Jordà & Taylor (2011), NBER WP 17150, p. 15 —
    <https://www.nber.org/system/files/working_papers/w17150/w17150.pdf>
11. Martínez-Camblor, Carleos & Corral (2013), *J. Korean Stat. Soc.* 42(1):71–81 —
    <https://doi.org/10.1016/j.jkss.2012.05.002>
12. Stata `roccomp` manual — <https://www.stata.com/manuals/rroccomp.pdf>;
    feature overview — <https://www.stata.com/features/overview/receiver-operating-characteristic>
13. Pepe, Longton & Janes (2009), *Stata Journal* 9(1) —
    <https://pmc.ncbi.nlm.nih.gov/articles/PMC2774909>
14. SSC archive index (Stata user commands, letter R) — <http://fmwww.bc.edu/repec/bocode/r/>
15. `rocauc-comparison` (Python, DeLong only) — <https://pypi.org/project/rocauc-comparison>
16. `ROCAnalysis.jl` — <https://juliapackages.com/p/rocanalysis>;
    `HypothesisTests.jl` — <https://github.com/JuliaStats/HypothesisTests.jl>
