# Why one score or split is not enough

**Purpose:** show why one warning sign cannot reveal every kind of problem.
**Read this when:** you are choosing what to monitor and want examples of what each measure can miss.
**Prerequisites:** read [Benign vs harmful shift](benign-vs-harmful-shift.md) for the difference between a change and harm.

Different measures notice different problems. A change in one measure can be harmless, while another measure may reveal a problem the first one missed. This example shows why it helps to choose measures based on the concern you want to detect.

This example uses the iris data from Kamulete (2022). The [R vignette](https://cran.r-project.org/web/packages/dsos/vignettes/motivation.html) has the plots and group definitions; the [paper](https://openreview.net/forum?id=S5UG2BLi9xc) has the full details. No code runs on this page. The examples below help you think through which measure to use.

## The example: two ways to form groups, four measures

The same iris observations are divided into a reference group (`source`) and a group under review (`target`) in two ways:

1. **Random split:** both groups are sampled from similar parts of the data.
2. **Dense-region split:** the group under review contains observations from a densely populated region.

Each split is checked with four measures. For measures tied to harm, higher values indicate more concern:

| Measure | What it tracks | What a high value might mean |
|---|---|---|
| Group probability `P(target\|x)` | How much the features resemble the group under review | The observation looks target-like; this is not harm by itself |
| Outlier score (isolation forest) | How unusual the inputs are | The observation may be unfamiliar |
| Prediction error (out-of-bag random forest) | How far predictions are from known outcomes | The model may be less accurate |
| Prediction uncertainty (standard error of the mean prediction) | How uncertain the model is | The prediction may be less reliable |

The paper reports `s = −log2(p)` to display p-values on a plot. For example, `s = 8` corresponds to a p-value of `2⁻⁸`. This transform is not an effect size: it changes the scale of the p-value, not the size or practical importance of a difference.

Here is how the example's terms map to this package:

| In the original example | In this package |
|---|---|
| A measure where higher means worse (group probability, outlier score, prediction error, prediction uncertainty) | One numeric value per observation; reverse the sign if lower means worse |
| Random split or dense-region split | `source` and `target` arrays |
| `s = −log2(p)` | Calculate `s = -np.log2(result.pvalue)` and report it beside `pvalue` |
| Four measures on two groupings | Run `Dsos` separately for each harm-oriented measure |

Report `s` beside the p-value if you want to compare results with the vignette plots.

## Finding 1: a group difference without a clear harm signal

**Random split:** the group-probability measure shows a difference (`s ≈ 8`). The prediction-error, outlier, and uncertainty measures do not show the same signal.

**What this means:** the groups are distinguishable, but this measure only says that observations look more like one group. It does not say that outcomes got worse. This is a useful example of why an alert is not a verdict.

## Finding 2: familiar-looking observations can still have problems

**Dense-region split:** the outlier measure does not show a difference because the observations are in a densely populated area. But prediction error and uncertainty do show differences. This dense area sits near the boundary between outcome classes, where the model makes more mistakes.

**What this means:** familiar inputs are not always safe inputs. An outlier check alone would miss this problem. Choose measures that reflect the failures you want to catch.

## How to use this idea

- **Use more than one warning sign when risks differ.** Group similarity, unusual inputs, uncertainty, and prediction error answer different questions.
- **Define the concern first.** Choose a measure that can reveal it, then set the direction so higher values mean more concern.
- **Keep the checks separate.** Use `MannWhitneyU` to check whether values rank differently. Use `Dsos` when you have a measure tied to a specific harm.
- **Read results in context.** A statistical signal needs follow-up; it is not proof of real-world harm.

No single split or measure proves that a system is safe. Match each check to a problem you want to prevent.

## Next steps

- Read [Benign vs harmful shift](benign-vs-harmful-shift.md) to choose a measure for a specific concern.
- Follow [Monitor model scores](../tutorials/monitor-credit.md) to compare several warning signs.

--8<-- "snippets/abbreviations.txt"
