# How established packages document the DeLong test for paired AUROCs

Research note, retrieved 2026-12-03. Quotations preserve spelling and wording;
typographic quotes, dashes and mathematical superscripts are normalised to plain
text. Anything not in quotation marks is **Paraphrase**. Version numbers are the
ones shown on the page or in the package `DESCRIPTION` at retrieval time.

Scope: wording used to (a) state the null and alternative hypothesis, (b) explain
the paired/correlated structure, (c) name the AUROC, (d) describe the
variance/covariance estimate, (e) name result fields, and (f) state assumptions
and warnings.

## Key findings

- The documented null is **equality of the two AUCs**, not a general claim about
  "discriminatory power". pROC encodes it as `null.value = 0` named
  `"difference in AUC"`; Stata prints `H0: area(mod1) = area(mod2)`.
- The clearest paired-structure explanations are pROC's paper ("multiple
  measurements on the same sample"), precrec's `auc_diff` ("the covariance is
  what makes it a paired test"), MedCalc ("dependent ROC curves (derived from the
  same cases)") and Stata's wide-form/long-form rule.
- Variance vocabulary differs by package: "U-statistics theory and asymptotic
  normality" (pROC paper), "structural components" and "midranks" (precrec),
  `V10`/`V01` and `S10`/`S01` (Stata), "AUC DeLong covariances" (WORC).
- Only pROC exposes the full R `htest` field set (`statistic`, `p.value`,
  `conf.int`, `estimate`, `null.value`, `method`, `alternative`, `data.name`).
  Stata, MedCalc and the Python packages use different names and, in several
  cases, return only z and p.
- `survivalROC` and `timeROC` do not document DeLong; no documented Julia DeLong
  implementation was found; no PyPI package named `delong` exists.

---

## 1. The canonical statement: DeLong, DeLong & Clarke-Pearson (1988)

PubMed abstract, <https://pubmed.ncbi.nlm.nih.gov/3203132/>:

> When two or more empirical curves are constructed based on tests performed on
> the same individuals, statistical analysis on differences between curves must
> take into account the correlated nature of the data. This paper presents a
> nonparametric approach to the analysis of areas under correlated ROC curves,
> by using the theory on generalized U-statistics to generate an estimated
> covariance matrix.

This sentence supplies the three ideas that recur in every package below:

1. the curves are built from **the same individuals**;
2. the analysis **must take into account the correlated nature of the data**;
3. the method is **nonparametric**, uses **generalized U-statistics**, and produces
   an **estimated covariance matrix**.

The paper title itself is the standard hypothesis frame: *"Comparing the areas
under two or more correlated receiver operating characteristic curves."*

---

## 2. R: `pROC`

### 2.1 `roc.test` — description and hypothesis

`pROC` 1.19.1 (2026-08-27).
Sources: <https://rdrr.io/cran/pROC/man/roc.test.html>,
<https://cran.r-project.org/web/packages/pROC/refman/pROC.html>.

Description, verbatim:

> This function compares two correlated (or paired) or uncorrelated (unpaired)
> ROC curves. Delong and bootstrap methods test for a difference in the
> (partial) AUC of the ROC curves. The Venkatraman method tests if the two
> curves are perfectly superposed.

Details, verbatim:

> Three methods are available: “delong”, “bootstrap” and “venkatraman” […]
> “delong” and “bootstrap” are tests over the AUC whereas “venkatraman”
> compares the the ROC curves themselves.

(The duplicated "the" is in the source.)

> If `alternative="two.sided"`, a two-sided test for difference in AUC is
> performed. If `alternative="less"`, the alternative is that the AUC of roc1
> is smaller than the AUC of roc2.

So the documented null is **no difference in AUC**; the null is not written as a
standalone sentence in the page, but is encoded in the `htest` field
`null.value`, named `"difference in AUC"` in the source. The printed R output
therefore reads, in effect, *"true difference in AUC is not equal to 0"*.

### 2.2 How `pROC` explains the paired structure

Verbatim, `roc.test` Details:

> If the `paired` argument is not provided, the `are.paired` function is
> employed to detect the paired status of the ROC curves. It will test if the
> original `response` is identical between the two ROC curves (this is always
> the case if the call is made with `roc.test.default`). This detection is
> unlikely to raise false positives, but this possibility cannot be excluded
> entierly. It would require equal sample sizes and `response` values and order
> in both ROC curves. If it happens to you, use `paired=FALSE`. If you know the
> ROC curves are paired you can pass `paired=TRUE`. However this is useless as
> it will be tested anyway.

`are.paired` documentation, <https://rdrr.io/cran/pROC/man/are.paired.html>:

> Two ROC curves are paired if they are built on two variables observed on the
> same sample.

> In practice, the paired status is granted if the `response` and `levels`
> vector of both ROC curves are identical.

`cov` documentation, <https://rdrr.io/cran/pROC/man/cov.html>, states the
consequence of failing the pairing check:

> The covariance can only be computed on paired data. This assumption is
> enforced by `are.paired`. If the ROC curves are not paired, the covariance is
> `0` and the message “ROC curves are unpaired.” is printed.

### 2.3 How `pROC` names the AUROC

`roc.test` Value:

> `estimate`: the AUC in the two ROC curves.

`auc` documentation, <https://rdrr.io/cran/pROC/man/auc.html>:

> Compute the area under the ROC curve
>
> This function computes the numeric value of area under the ROC curve (AUC)
> with the trapezoidal rule.

The pROC paper adds the interpretation (Robin et al. 2011, BMC Bioinformatics
12:77, <https://doi.org/10.1186/1471-2105-12-77>):

> In the ROC context, the area under the curve (AUC) measures the performance of
> a classifier and is frequently applied for method comparison. A higher AUC
> means a better classification.

### 2.4 How `pROC` describes the DeLong computation

`roc.test` Computational details, verbatim:

> With `method="delong"`, the processing is done as described in DeLong *et al.*
> (1988) for paired ROC curves, using the algorithm of Sun and Xu (2014). Only
> comparison of two ROC curves is implemented. The method has been extended for
> unpaired ROC curves where the p-value is computed with an unpaired t-test with
> unequal sample size and unequal variance […]

The unpaired extension is **not** the DeLong covariance test; it substitutes an
unpaired t-test. Worth stating explicitly in any methods text.

The paper gives the theory in one sentence:

> The second method to compare AUCs implemented in *pROC* was developed by
> DeLong *et al.* [17] based on U-statistics theory and asymptotic normality. As
> this test does not require bootstrapping, it runs significantly faster, but it
> cannot handle pAUC or smoothed ROC curves.

And the reason correlation matters:

> For both tests, since the variance depends on the covariance of the ROC curves
> (Equation 3), strongly correlated ROC curves can have similar AUC values and
> still be significantly different.

The paper also defines the terminology explicitly:

> Two ROC curves are "paired" (or sometimes termed "correlated" in the
> literature) if they derive from multiple measurements on the same sample.

### 2.5 `ci.auc`, `var`, `cov`: variance and covariance wording

`ci.auc` (`method="delong"`), <https://rdrr.io/cran/pROC/man/ci.auc.html>:

> With `method="delong"`, the variance of the AUC is computed as defined by
> DeLong *et al.* (1988) using the algorithm by Sun and Xu (2014) and the CI is
> deduced with `qnorm`.

`var`, <https://rdrr.io/cran/pROC/man/var.html>:

> These functions compute the variance of the AUC of a ROC curve.

> With `method="delong"`, the processing is done as described in Hanley and
> Hajian-Tilaki (1997) using the algorithm by Sun and Xu (2014).

Note the inconsistency: `ci.auc` cites DeLong et al. (1988); `var` cites Hanley
and Hajian-Tilaki (1997), while both cite Sun and Xu (2014) for the algorithm.
Do not quote `var` as saying "DeLong variance" without this caveat.

`cov` gives, in its **bootstrap** section, the variance identity used to obtain
the covariance:

> The following formula is used to compute the final covariance:
> `Var[AUC1] + Var[AUC2] - 2cov[AUC1,AUC2]`

and, in its description:

> This function computes the covariance between the AUC of two correlated (or
> paired) ROC curves.

### 2.6 Result fields (`htest`)

`roc.test` Value, verbatim:

| Field | Documented meaning |
| --- | --- |
| `p.value` | "the p-value of the test." |
| `statistic` | "the value of the Z (`method="delong"`) or D (`method="bootstrap"`) statistics." |
| `conf.int` | "the confidence interval of the test (currently only returned for the paired DeLong's test). Has an attribute `conf.level` specifiying the level of the test." |
| `alternative` | "the alternative hypothesis." |
| `method` | "the character string “DeLong's test for two correlated ROC curves” (if `method="delong"`) or “Bootstrap test for two correlated ROC curves” (if `method="bootstrap"`)." |
| `null.value` | "the expected value of the statistic under the null hypothesis, that is 0." (source names it `"difference in AUC"`) |
| `estimate` | "the AUC in the two ROC curves." |
| `data.name` | "the names of the data that was used." |
| `parameter` | "for `method="bootstrap"` only: the values of the `boot.n` and `boot.stratified` arguments." |

Important detail: `conf.int` is the CI of the **difference**, not of either AUC.
`ci_delong_paired` computes `d ± qnorm(...) * sig`, where `d` is the AUC
difference. This differs from Python packages that return one CI per model.

### 2.7 Warnings and assumptions in `pROC`

Verbatim, from `roc.test` Warnings and Errors:

> Both DeLong and Venkatraman's test ignores the direction of the ROC curve so
> that if two ROC curves have a different differ in the value of `direction`,
> the warning “(DeLong|Venkatraman)'s test should not be applied to ROC curves
> with different directions.” is printed. However, the spurious test is
> enforced.

> When both ROC curves have an `auc` of 1 (or 100%), their variances and
> covariance will always be null, and therefore the p-value will always be 1.
> This is true for both “delong”, “bootstrap” and “venkatraman” methods. This
> result is misleading, as the variances and covariance are of course not null.
> A `warning` will be displayed to inform of this condition, and of the
> misleading output.

> Using “delong” for partial AUC and smoothed ROCs is not supported in pROC and
> result in an error.

The asymptotic normal reference is implicit in "Z statistic" and `qnorm`; the
page does not use the phrase "asymptotic normality" in `roc.test` itself, but the
paper does.

---

## 3. R: `precrec` — the clearest modern wording

`precrec` 0.24.0 (CRAN), pkgdown site.
Sources: <https://evalclass.github.io/precrec/reference/auc_delong.html>,
<https://evalclass.github.io/precrec/reference/auc_diff.html>.

This is the most explicit documentation of the paired structure and of *why*
separate CIs are misleading.

`auc_delong` description:

> `auc_delong` calculates the ROC AUC of every model on one test set together
> with the variance and covariance of those AUCs, exactly rather than by
> resampling. `auc_ci()` turns the result into confidence intervals and
> `auc_diff()` into comparisons between models.

Value:

> The covariance matrix of the AUCs is attached as the `cov` attribute, and is
> what makes the comparison in `auc_diff()` a paired one.

Details:

> The ROC AUC is a Mann-Whitney U statistic, so its variance follows from the
> structural components of that statistic and needs no bootstrap.

> The ROC AUC is a U statistic - the probability that a random positive outranks
> a random negative - and everything below rests on that.

Variance section, verbatim (formatting flattened):

> Write `m` for the positives and `n` for the negatives. Each positive `i` and
> each negative `j` contributes a structural component - the share of the other
> class it beats:
>
> `V10[i] = (1 / n) * sum over j of psi(x[i], y[j])`
>
> `V01[j] = (1 / m) * sum over i of psi(x[i], y[j])`
>
> where `psi` is 1 when the positive outranks the negative, 0.5 when they are
> tied and 0 otherwise - the same half credit for a tie that the AUC itself
> gives. The variance is then
>
> `var(auc) = var(V10) / m + var(V01) / n`
>
> and for two models on the same test set the covariance is the same expression
> with the covariance of their components. Both are computed from midranks
> rather than from all `m * n` comparisons, so the cost is a sort rather than a
> product.

`auc_diff` gives the paired-test rationale:

> The comparison is paired either way. With a bootstrap both models are scored
> on the same resample, so the difference is calculated within a resample and
> the spread of those differences is what the interval describes; with DeLong
> the pairing is carried by the covariance between the two AUCs. Two separate
> intervals from `auc_ci()` cannot be read this way - they can overlap while the
> difference is still clearly on one side of zero, because they say nothing
> about how the two models move together.

> Given an `aucdelong` object the standard error of the difference comes out of
> the covariance matrix,
>
> `se = sqrt(var(auc1) + var(auc2) - 2 * cov(auc1, auc2))`
> `z_values = diffs / se`
> `p_values = 2 * pnorm(-abs(z_values))`
>
> and the covariance is what makes it a paired test: two models scored on the
> same test set rise and fall together, and dropping the last term would
> overstate how uncertain their difference is.

Assumption:

> The variance is an **asymptotic** one. It describes how the AUC would move over
> repeated samples of the same size, and the interval built from it is a normal
> one, so both get better as the test set grows. On a small or badly imbalanced
> test set the percentile interval of `auc_boot()` is the safer reading […]

Result names: data frame columns `modnames`, `curvetypes`, `aucs`, `error`
(standard error), with `cov` attribute. `auc_diff` returns `diffs`,
`lower_bound`, `upper_bound`, `z_values`, `p_values`.

---

## 4. R: `survivalROC` and `timeROC`

### 4.1 `survivalROC` 1.0.3.1 (2013-01-13)

Source: <https://rdrr.io/cran/survivalROC/man/survivalROC.html>.

> This function creates time-dependent ROC curve from censored survival data
> using the Kaplan-Meier (KM) or Nearest Neighbor Estimation (NNE) method of
> Heagerty, Lumley and Pepe, 2000

It returns `TP`, `FP`, `cut.values` and `AUC` at a time point. There is **no
DeLong test and no comparison of two AUCs** in the package documentation (no
occurrence of "DeLong").

### 4.2 `timeROC` 0.4.1 (2019-12-18)

Source: <https://rdrr.io/cran/timeROC/man/timeROC.html>,
<https://rdrr.io/cran/timeROC/man/compare.html>.

`timeROC` does **not** document DeLong. It compares paired time-dependent AUCs
with an iid/influence-function representation. Its wording is nevertheless a
good model for paired language.

Description:

> Inverse Probability of Censoring Weighting (IPCW) estimation of
> Cumulative/Dynamic time-dependent ROC curve. […] Computation of the
> iid-representation of areas under time-dependent ROC curves is implemented.
> This enables computation of inference procedures: Confidence intervals and
> tests for comparing two AUCs of two different markers measured on the same
> subjects.

`compare` description:

> This function computes the p-value for testing the null hypothesis that
> asserts that two time-dependent AUCs of two markers are equal. The two markers
> must have been measured on the same subjects.

`compare` details:

> For each time points, the function computes the difference between estimated
> AUCs of both markers, the variance of the difference using the
> iid-representation of the AUC estimators, and return the p-value of the
> comparison test. For each time point "t", the null hypothesis that is tested
> is : "AUC of both markers are equal at time "t" ".

> […] the vector of the differences of AUCs are asymptotically normally
> distributed, and that […] the variance-covariance matrix can be consistently
> estimated using the iid-representations of the AUC estimators at all time
> points.

---

## 5. Python

### 5.1 `MLstatkit` 0.1.91 (2025-09-19)

Sources: <https://pypi.org/project/MLstatkit/>,
<https://github.com/Brritany/MLstatkit>.

> **DeLong's test** (`Delong_test`) for comparing the AUCs of two correlated ROC
> curves.

> `Delong_test` function enables a statistical evaluation of the differences
> between the **areas under two correlated Receiver Operating Characteristic
> (ROC) curves derived from distinct models**.

> Since version `0.1.8`, the function also supports returning **confidence
> intervals (CIs)** for the AUCs of both models, similar to the functionality of
> `roc.test` in R.

Implementation basis:

> The implementation of `Delong_test` in MLstatkit is based on […] Xu Sun and
> Weichao Xu, "Fast implementation of DeLong's algorithm for comparing the areas
> under correlated receiver operating characteristic curves," IEEE Signal
> Processing Letters, vol. 21, no. 11, pp. 1389-1393, 2014.

Result names: `z`, `p_value`, optional `ci_A`, `ci_B`, `auc_A`, `auc_B`, and an
`info` dict with `method` (`"delong"` or `"bootstrap"`), `var_diff` ("variance
of the AUC difference (if DeLong was used)"), `tie_rate_A`, `tie_rate_B`
("tie proportions in model A and B scores"), `n_pos`, `n_neg`, `n_boot`,
`messages`.

Assumption wording: `alpha` is the "Confidence level for the AUC confidence
intervals (normal approximation, clipped to [0, 1])." The changelog says 0.1.91
added "automatic bootstrap fallback when variance degenerates."

Gaps: the docs do **not** state a formal null hypothesis, do not offer an
`alternative` argument, and do not give a covariance formula. Per-model CIs, not
a CI of the difference.

### 5.2 `rocauc-comparison` 0.1.1

Source: <https://pypi.org/project/rocauc-comparison/>.

> A package for comparing ROC AUC scores using DeLong's method.

> This package provides a statistical test to determine if the difference
> between two ROC AUC scores is statistically significant.

> **Compare Two ROC AUC Scores**: Use DeLong's test to compare the ROC AUC
> scores of two models.
> **Calculate AUC Variance**: Compute the variance of a single ROC AUC score
> using DeLong's method.

Returns a `DelongTestResult` named tuple with `p_value` and `log10_p_value`.

### 5.3 WORC (`WORC.statistics.delong`)

Source: <https://worc.readthedocs.io/en/latest/autogen/WORC.statistics.html>.

> Adopted from <https://github.com/yandexdataschool/roc_comparison>.

> `delong_roc_test(ground_truth, predictions_one, predictions_two)`
> Computes log(p-value) for hypothesis that two ROC AUCs are different.

> `fastDeLong(...)`: Fast DeLong test computation. The fast version of DeLong's
> method for computing the covariance of unadjusted AUC. […] Returns: (AUC
> value, DeLong covariance)

> `compute_midrank(x)`: Computes midranks.

> `calc_pvalue(aucs, sigma)`: … `sigma`: AUC DeLong covariances.

Wording trap: "hypothesis that two ROC AUCs are different" describes the
**alternative**, not the null, and the function returns log10(p), not p.

### 5.4 Python negative findings (verified, so nobody cites a phantom)

- **No `delong` distribution on PyPI.** `https://pypi.org/pypi/delong/json` and
  `https://pypi.org/simple/delong/` both return 404 (checked 2026-12-03). There is
  no official PyPI package named simply `delong`.
- **`pROC` on PyPI is unrelated.** `pROC` 1.0 on PyPI is "Simple interface to
  Linux process information", not the R ROC package.
- **`scikit-posthocs` 0.18.0** documentation contains no DeLong test (no
  occurrence of "DeLong" in its API index or landing page).
- The widely copied Python implementation is the GitHub project
  <https://github.com/yandexdataschool/roc_comparison>, not a documented PyPI
  library. WORC vendors it and documents it.

No claim is made here about `statsmodels`, `scikit-learn` or `torchmetrics`
beyond this: I found no DeLong test for paired AUROCs in the public API pages
consulted. Use the packages above when a citable implementation is needed.

---

## 6. Stata: `roccomp`, `roctab`, `rocreg`

Sources (Stata 19 manuals, © 1985–2025):
<https://www.stata.com/manuals/rroccomp.pdf>,
<https://www.stata.com/manuals/rroctab.pdf>,
<https://www.stata.com/manuals/rrocreg.pdf>.

### 6.1 `roccomp` — tests of equality of ROC areas

Description, verbatim:

> `roccomp` tests the equality of two or more ROC areas obtained from applying
> two or more test modalities to the same sample or to independent samples.
> `roccomp` expects the data to be in wide form when comparing areas estimated
> from the same sample and in long form for areas estimated from independent
> samples.

Remarks:

> The command syntax is slightly different if the ROC curves are correlated
> (that is, different diagnostic tests are applied to the same sample) or
> independent (that is, diagnostic tests are applied to different samples).

> Because each modality was applied to the same sample of phantoms, the two sets
> of outcomes are correlated.

> For each curve, `roccomp` reports summary statistics and provides a test for
> the equality of the area under the curves, using an algorithm suggested by
> DeLong, DeLong, and Clarke-Pearson (1988).

Printed output and hypothesis wording (excerpt):

```
H0: area(mod1) = area(mod2)
chi2(1) = 2.31    Prob>chi2 = 0.1282
```

```
H0: area(mod1) = area(mod2) = area(mod3)
chi2(2) = 6.54    Prob>chi2 = 0.0381
```

> By default, `roccomp` tests whether the areas under the ROC curves are all
> equal. Other comparisons can be tested by creating a contrast matrix […]

> Although the area under the ROC curve for modality 2 is larger than that of
> modality 1, the χ2 test yielded a p-value of 0.1282, suggesting that there is
> no significant difference between these two areas.

The manual demonstrates the effect of ignoring pairing. The same two AUCs
(0.8828 and 0.9302) give:

- correlated/wide form: `chi2(1) = 2.31`, `Prob>chi2 = 0.1282`;
- independent/long form: `chi2(1) = 1.35`, `Prob>chi2 = 0.2447`.

This is a compact, citable illustration that the test statistic depends on the
assumed covariance structure, not only on the AUCs.

Stored results (field names as documented):

- `r(N_g)` — number of groups
- `r(p)` — p-value for χ2 test
- `r(df)` — χ2 degrees of freedom
- `r(chi2)` — χ2
- `r(V)` — variance–covariance matrix

Methods and formulas, verbatim in substance:

> Let θ̂ be the estimated area under the curve, and let X_i, i = 1, 2, …, N_a and
> Y_j, j = 1, 2, …, N_n be the values of the diagnostic test for the abnormal and
> normal subjects, respectively.

> V^r_10(X_i) = (1/N_n) Σ_j ψ(X^r_i, Y^r_j)
>
> V^r_01(Y_j) = (1/N_a) Σ_i ψ(X^r_i, Y^r_j)
>
> ψ(X^r, Y^r) = 1 if Y^r < X^r; 1/2 if Y^r = X^r; 0 if Y^r > X^r.

> S^r,s_10 = (1/(N_a − 1)) Σ_i {V^r_10(X_i) − θ̂_r}{V^s_10(X_i) − θ̂_s}
>
> S^r,s_01 = (1/(N_n − 1)) Σ_j {V^r_01(Y_j) − θ̂_r}{V^s_01(Y_j) − θ̂_s}
>
> S = (1/N_a) S_10 + (1/N_n) S_01

> Let L be a contrast matrix defining the comparison, so that
> (θ̂ − θ)′L′(LSL′)⁻¹L(θ̂ − θ) has a χ2 distribution with degrees of freedom
> equal to the rank of LSL′.

This is the DeLong covariance written out in full, with subject-level
components V10/V01 and a Wald χ² for a general contrast. `roccomp` supports
k ≥ 2 curves, unlike `pROC`'s DeLong path.

### 6.2 `roctab` — single-curve DeLong standard error

Options:

> `bamber` specifies that the standard error for the area under the ROC curve be
> calculated using the method suggested by Bamber (1975). Otherwise, standard
> errors are obtained as suggested by DeLong, DeLong, and Clarke-Pearson (1988).
>
> `hanley` specifies that the standard error for the area under the ROC curve be
> calculated using the method suggested by Hanley and McNeil (1982). Otherwise,
> standard errors are obtained as suggested by DeLong, DeLong, and
> Clarke-Pearson (1988).

Remarks:

> By default, `roctab` calculates the standard error for the area under the
> curve by using an algorithm suggested by DeLong, DeLong, and Clarke-Pearson
> (1988) and asymptotic normal confidence intervals.

Methods and formulas repeat the same V10/V01, S10/S01 definitions and:

> var(θ̂) = (1/N_a) S_10 + (1/N_n) S_01

Output vocabulary: the column is `ROC area`, with `Std. err.` and
`[95% conf. interval]`; the header is `ROC Asymptotic normal`.

### 6.3 `rocreg` — ROC regression, not a pairwise DeLong test

Description:

> The `rocreg` command is used to perform receiver operating characteristic (ROC)
> analyses with rating and discrete classification data under the presence of
> covariates.

It estimates the AUC under covariates by nonparametric bootstrap or probit
(bootstrap or ML). Options include `auc` — "estimate total area under the ROC
curve; the default" — plus `roc()`, `invroc()` and `pauc()`. Output reads
`Area under curve = 0.9131  se(area) = 0.0129`.

`rocreg` does **not** perform pairwise DeLong comparisons of two correlated
curves, and its documentation does not present the DeLong covariance formula.
Do not cite it as a DeLong test.

---

## 7. Julia

No documented DeLong test was found.

- `ROCAnalysis.jl` 0.3.1 docs (<https://docs.juliahub.com/ROCAnalysis/GJ3BH/0.3.1/>)
  document `auc()` and ROC/DET analysis. There is no occurrence of "DeLong" on
  the package page or README.
- `ROC.jl` README documents `AUC` and "Area under" the ROC curve, with no
  DeLong test and no paired-AUC comparison.
- I found no Julia package or doc page presenting itself as a documented DeLong
  implementation in web searches.

Consequence: for Julia, cite pROC or Stata as the methodological source, or
call out to R/Python. There is no Julia primary documentation to quote.

---

## 8. Commercial reference: MedCalc

Source: <https://www.medcalc.org/en/manual/comparison-of-roc-curves.php>
(manual © 2026).

> Use **Comparison of ROC curves** to test the statistical significance of the
> difference between the areas under 2 to 6 dependent ROC curves (derived from
> the same cases) with the method of DeLong et al. (1988) or Hanley & McNeil,
> 1983.

> **DeLong et al.**: use the method of Delong et al. (1988) for the calculation
> of the Standard Error of the Area Under the Curve (AUC) and of the difference
> between two AUCs (recommended).

> If P is less than the conventional 5% (P<0.05), the conclusion is that the two
> compared areas are significantly different.

Result labels:

| Label | Meaning |
| --- | --- |
| `Difference between areas` | AUC₁ − AUC₂ |
| `Standard Error` | SE of the difference (DeLong) |
| `95% Confidence Interval` | CI for the difference |
| `z statistic` | z |
| `Significance level` | P |

MedCalc's phrase **"dependent ROC curves (derived from the same cases)"** is
the most compact paired-structure wording found.

---

## 9. Terminology map

### 9.1 The hypothesis

| Source | Exact wording |
| --- | --- |
| pROC | "test for a difference in the (partial) AUC of the ROC curves" |
| pROC `null.value` | "the expected value of the statistic under the null hypothesis, that is 0"; name `"difference in AUC"` |
| precrec `auc_diff` | "the difference between their AUCs with a confidence interval around it" |
| Stata `roccomp` | "H0: area(mod1) = area(mod2)"; "tests whether the areas under the ROC curves are all equal" |
| timeROC | "the null hypothesis that asserts that two time-dependent AUCs of two markers are equal" |
| MLstatkit | "statistical evaluation of the differences between the areas under two correlated ROC curves" |
| rocauc-comparison | "determine if the difference between two ROC AUC scores is statistically significant" |
| WORC | "hypothesis that two ROC AUCs are different" (actually the alternative) |
| MedCalc | "test the statistical significance of the difference between the areas under 2 to 6 dependent ROC curves" |

Suggested neutral wording (paraphrase, not a quotation):

> The test evaluates the null hypothesis that the two AUCs are equal, against the
> alternative that they differ, using the observed difference in AUC and its
> standard error.

### 9.2 The paired/correlated structure

Best reusable sentences, in descending order of directness:

1. "two correlated (or paired) ROC curves" — pROC.
2. "dependent ROC curves (derived from the same cases)" — MedCalc.
3. "two different markers measured on the same subjects" — timeROC.
4. "different diagnostic tests are applied to the same sample" — Stata.
5. "they derive from multiple measurements on the same sample" — pROC paper.
6. "tests performed on the same individuals" — DeLong abstract.
7. "statistical analysis on differences between curves must take into account
   the correlated nature of the data" — DeLong abstract.
8. "the variance depends on the covariance of the ROC curves" — pROC paper.
9. "the covariance is what makes it a paired test: two models scored on the same
   test set rise and fall together, and dropping the last term would overstate
   how uncertain their difference is" — precrec.
10. "two separate intervals … can overlap while the difference is still clearly
    on one side of zero, because they say nothing about how the two models move
    together" — precrec.

Stata adds the operational test: wide form for correlated data, long form for
independent data.

### 9.3 Naming the AUROC

| Term | Where it appears |
| --- | --- |
| "area under the ROC curve (AUC)" | pROC, Stata `roctab`, MedCalc, timeROC |
| "AUC" | pROC `roc.test`, precrec, MLstatkit, rocauc-comparison |
| "ROC area" | Stata `roccomp` output column; page title "Tests of equality of ROC areas" |
| "ROC AUC" | precrec, WORC, MLstatkit, rocauc-comparison |
| "U statistic" / "Mann-Whitney U statistic" | precrec |
| "c-statistic" | not used on any DeLong page reviewed |
| "concordance index" | not used on any DeLong page reviewed |
| "discrimination" | only in general prose ("without any discrimination power", pROC paper) |

Guidance: if you write "c-statistic" or "concordance index", you are translating,
not quoting. The DeLong literature says AUC / area under the ROC curve.

### 9.4 Variance and covariance vocabulary

| Phrase | Source | What it names |
| --- | --- | --- |
| "U-statistics theory and asymptotic normality" | pROC paper | theoretical basis |
| "generalized U-statistics … estimated covariance matrix" | DeLong abstract | theoretical basis |
| "variance of the AUC is computed as defined by DeLong et al. (1988)" | pROC `ci.auc` | variance |
| "structural components" | precrec | V10/V01 |
| "V10(X_i)", "V01(Y_j)" | Stata `roctab`, `roccomp` | subject-level components |
| "S10", "S01", "S = (1/N_a)S10 + (1/N_n)S01" | Stata | covariance matrix |
| "computed from midranks" | precrec | computational method |
| "compute_midranks" | WORC | computational method |
| "AUC DeLong covariances" | WORC | covariance |
| "variance of the AUC difference" (`var_diff`) | MLstatkit | variance of difference |
| "Standard Error of the Area Under the Curve (AUC) and of the difference between two AUCs" | MedCalc | SE |
| "the algorithm by Sun and Xu (2014)" | pROC | fast implementation |

"Placement values" is **not** user-facing terminology in pROC's Rd pages; the
word `placements` occurs only in the internal source (`R/delong.R`). If you want
that term, precrec's "structural components" is the documented public phrase,
and Stata's V10/V01 is the explicit formula.

### 9.5 Result-field map

| Concept | pROC | Stata `roccomp` | MedCalc | MLstatkit | rocauc-comparison | WORC | precrec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| statistic | `statistic` (Z) | `r(chi2)`, `r(df)` | `z statistic` | `z` | — | — | `z_values` |
| p-value | `p.value` | `r(p)`, `Prob>chi2` | `Significance level` | `p_value` | `p_value`, `log10_p_value` | log10 p | `p_values` |
| estimate | `estimate` (AUC1, AUC2) | `ROC area` column | AUC table | `auc_A`, `auc_B` | — | AUC from `fastDeLong` | `aucs` |
| interval | `conf.int` (difference, paired DeLong only) | per-area `[95% conf. interval]` | `95% Confidence Interval` (difference) | `ci_A`, `ci_B` (per model) | — | — | `lower_bound`, `upper_bound` |
| null | `null.value` = 0, named "difference in AUC" | `H0: area(...) = area(...)` | implicit | — | — | — | — |
| method | `method` = "DeLong's test for two correlated ROC curves" | "algorithm suggested by DeLong…" | "DeLong et al." | `info$method` = "delong" | "DeLong's method" | "DeLong covariance" | "DeLong's standard error" |
| alternative | `alternative` = two.sided/less/greater | contrast matrix | two-sided P only | — | — | — | `alternative` in `auc_diff` |
| data / n | `data.name` | — | variable names | — | — | — | `n` |

### 9.6 Assumptions and warnings

| Assumption / warning | Source and wording |
| --- | --- |
| Asymptotic normal reference | precrec: "The variance is an **asymptotic** one… the interval built from it is a normal one"; Stata: "asymptotic normal confidence intervals"; timeROC: "asymptotically normally distributed" |
| Large-sample χ² | Stata: χ² with df = rank(LSL′); no small-sample correction documented |
| Paired data required | pROC `cov`: "The covariance can only be computed on paired data"; MedCalc: "dependent ROC curves (derived from the same cases)" |
| Same subjects | timeROC: "must have been measured on the same subjects" |
| Ties | Stata: ψ = 1/2 for Y = X; precrec: "0.5 when they are tied … the same half credit for a tie that the AUC itself gives"; MLstatkit reports `tie_rate_A/B` |
| Degenerate AUC = 1 | pROC: variances/covariance null, p always 1, "This result is misleading"; MLstatkit: bootstrap fallback when variance degenerates; precrec: `z_values` NA when no standard error |
| Small / imbalanced samples | precrec: "On a small or badly imbalanced test set the percentile interval of `auc_boot()` is the safer reading" |
| Direction mismatch | pROC: "should not be applied to ROC curves with different directions" |
| Partial AUC / smoothed curves | pROC `ci.auc`/`var`: warning and bootstrap fallback ("Using DeLong for partial AUC is not supported. Using bootstrap test instead."); pROC `roc.test`: DeLong "not supported" and results in an error |
| Multiple comparisons | Stata `rocgold` offers Bonferroni/Šidák; pROC paper: "Multiple testing is not accounted for" |

---

## 10. Writing guidance and traps

1. **Say "paired" or "correlated", and say why.** A workable formula is:
   *two correlated ROC curves derived from the same cases*. Add the consequence:
   *because the AUCs are correlated, the variance of their difference is not the
   sum of their variances.* That consequence is a paraphrase, but it is exactly
   the algebra in pROC `cov` and precrec `auc_diff`.

2. **Do not call the unpaired procedure "DeLong".** pROC explicitly says its
   unpaired path uses "an unpaired t-test with unequal sample size and unequal
   variance". Stata treats independent samples as a separate design (long form).

3. **Do not say "no difference in discriminatory power" unless you define it.**
   The documented null is about **areas/AUCs**, not a general claim about
   discrimination. Stata: "areas under the ROC curves are all equal"; pROC:
   "difference in AUC".

4. **`conf.int` in pROC is for the difference.** Python packages that return
   `ci_A` and `ci_B` are returning per-model intervals, which precrec warns
   cannot be used to infer a difference.

5. **Capitalisation.** pROC uses "Delong" in prose and "DeLong's test" in the
   `method` string; MLstatkit uses `Delong_test`; the paper is "DeLong". Use
   "DeLong" in formal text, and preserve code identifiers exactly.

6. **The `var` citation discrepancy in pROC.** `var` cites Hanley &
   Hajian-Tilaki (1997); `ci.auc` cites DeLong et al. (1988). Both use Sun & Xu
   (2014). If you claim "pROC computes the DeLong variance", cite `ci.auc`, not
   `var`.

7. **`pROC` DeLong is two-curve only.** For k > 2 use Stata `roccomp` or a
   contrast-based implementation. Do not imply pROC handles k curves.

8. **Report the statistic type.** pROC reports Z for DeLong; Stata reports χ²
   (1 df for a two-curve comparison) and stores it in `r(chi2)`; MedCalc reports
   z. A z² is a 1-df χ², so the numbers are reconcilable, but the labels are not
   interchangeable in prose.

9. **State the software and version.** The method string, defaults and
   fallbacks differ: pROC 1.19.1, precrec 0.24.0, Stata 19, MLstatkit 0.1.91.
   For reproducible claims, name the version and whether DeLong or bootstrap was
   used.

10. **Avoid inventing a PyPI `delong` package.** It does not exist (404). Use
    MLstatkit, rocauc-comparison, or the yandexdataschool reference code as
    vendored in WORC.

---

## 11. Source list

| Source | Version / date | URL |
| --- | --- | --- |
| DeLong, DeLong & Clarke-Pearson, *Biometrics* 44:837–845 | 1988 | <https://pubmed.ncbi.nlm.nih.gov/3203132/> |
| Robin et al., pROC paper, *BMC Bioinformatics* 12:77 | 2011 | <https://doi.org/10.1186/1471-2105-12-77> |
| pROC `roc.test` | 1.19.1, 2026-08-27 | <https://rdrr.io/cran/pROC/man/roc.test.html> |
| pROC `ci.auc` | 1.19.1 | <https://rdrr.io/cran/pROC/man/ci.auc.html> |
| pROC `var` | 1.19.1 | <https://rdrr.io/cran/pROC/man/var.html> |
| pROC `cov` | 1.19.1 | <https://rdrr.io/cran/pROC/man/cov.html> |
| pROC `are.paired` | 1.19.1 | <https://rdrr.io/cran/pROC/man/are.paired.html> |
| pROC reference manual (single page) | 1.19.1 | <https://cran.r-project.org/web/packages/pROC/refman/pROC.html> |
| precrec `auc_delong` | 0.24.0 | <https://evalclass.github.io/precrec/reference/auc_delong.html> |
| precrec `auc_diff` | 0.24.0 | <https://evalclass.github.io/precrec/reference/auc_diff.html> |
| survivalROC | 1.0.3.1, 2013-01-13 | <https://rdrr.io/cran/survivalROC/man/survivalROC.html> |
| timeROC | 0.4.1, 2019-12-18 | <https://rdrr.io/cran/timeROC/man/timeROC.html> |
| timeROC `compare` | 0.4.1 | <https://rdrr.io/cran/timeROC/man/compare.html> |
| Stata `roccomp` manual | Stata 19 | <https://www.stata.com/manuals/rroccomp.pdf> |
| Stata `roctab` manual | Stata 19 | <https://www.stata.com/manuals/rroctab.pdf> |
| Stata `rocreg` manual | Stata 19 | <https://www.stata.com/manuals/rrocreg.pdf> |
| MLstatkit | 0.1.91, 2025-09-19 | <https://pypi.org/project/MLstatkit/> |
| rocauc-comparison | 0.1.1 | <https://pypi.org/project/rocauc-comparison/> |
| WORC statistics docs | latest | <https://worc.readthedocs.io/en/latest/autogen/WORC.statistics.html> |
| MedCalc manual | © 2026 | <https://www.medcalc.org/en/manual/comparison-of-roc-curves.php> |
| ROCAnalysis.jl docs | 0.3.1 | <https://docs.juliahub.com/ROCAnalysis/GJ3BH/0.3.1/> |
| ROC.jl README | master | <https://github.com/diegozea/ROC.jl> |
| Sun & Xu, *IEEE Signal Processing Letters* 21:1389–1393 | 2014 | <https://doi.org/10.1109/LSP.2014.2337313> |
