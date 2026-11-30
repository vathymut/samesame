# Why one score or split is not enough

**Purpose:** explain why no single score or split reveals each harm.
**Read this when:** you choose a score and need failure examples.
**Prerequisites:** read [Benign vs harmful shift](benign-vs-harmful-shift.md) first. It defines shift and harm.

One score misses some harms and one split misses others. Real harms hide in blind spots. The right score finds them.

The iris example comes from Kamulete (2022). Plots and split definitions appear in the [R vignette](https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html). See the [paper](https://openreview.net/forum?id=S5UG2BLi9xc) for full details. No code runs here. The patterns below guide score choice.

## The setup: two splits, four scores

The same iris data splits into `source` and `target` in two ways:

1. **Random sampling** creates groups with similar distributions.
2. **Dense-region split** keeps only the densest region as the test-like set.

Each split uses four scores. Higher scores mean more concern for harm-tied scores:

| Score | What it tracks | Harmful on its own? |
|---|---|---|
| domain probability `P(target\|x)` | Source-target discrimination | No, it means target-like |
| Density-based outlier score (isolation forest) | Atypicality | It flags unfamiliar inputs |
| Residual error (out-of-bag RF) | Prediction error (needs labels) | Yes, when larger error marks harm |
| Prediction uncertainty (SE of mean prediction) | Model uncertainty | It flags unreliable predictions |

Results use `s = −log2(p)`. `s = k` means `p = 2⁻ᵏ`.

Map the vignette to Python:

| R vignette idea | Python equivalent |
|---|---|
| Score with higher = worse (domain probability, isolation forest, out-of-bag error, SE of mean prediction) | One score array per observation; negate when lower marks harm |
| Random split versus dense-region split | `source` versus `target` arrays |
| `s = −log2(p)` | `s = -np.log2(result.pvalue)` next to `pvalue` |
| Four scores on two splits | One `Dsos` call per score |

Report `s` next to the p-value when you compare with the vignette plots.

## Finding 1: a detected shift without harm

**Random split:** the domain probability score rejects (`s ≈ 8`). Residual, density, and uncertainty scores stay compatible with the null.

**Reading:** `MannWhitneyU` tests whether target-over-source AUROC differs from 0.5. It does not test whether outcomes got worse. A shift flag without harm is benign.

## Finding 2: familiar points are not safe

**Dense split:** density detection does not reject the null. Points lie in densely sampled regions. Residual-error and uncertainty tests still reject the null. The densest region overlaps the class boundary. The classifier makes more errors there.

**Reading:** outlier watch alone misses harm in densely sampled regions. The score must match the failure mode.

## What this means in practice

- **No universal score exists.** Discrimination, atypicality, confidence, and error disagree on one split.
- **Separate the questions.** Use `MannWhitneyU` as a rank-based shift screen. Call `Dsos` on a harm-oriented score when tail movement warrants action.
- **Choose deliberately.** Define harm first. Select the score next. Orient the score before testing. Read results with context and ESS.

One split never proves safety. Match the score to the harm you fear.

## Next steps

- Read [Benign vs harmful shift](benign-vs-harmful-shift.md).
- Run [Monitor model scores](../tutorials/monitor-credit.md).
- Read [Before you test](../tutorials/before-you-test.md).

--8<-- "snippets/abbreviations.txt"
