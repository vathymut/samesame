# Common-support weighting

**Purpose:** explain how to compare groups with different mixes of people or items.
**Read this when:** a group difference might reflect who is in each group, not only the values you are comparing.
**Prerequisites:** you have a reference group and a group under review, and their features overlap at least in part.

Suppose the group under review has higher predicted risk. That could reflect higher risk among similar people, or simply a different mix of people. Common-support weighting gives more influence to observations in regions of covariate overlap—the feature profiles represented in both groups. It cannot create comparisons where the data have no overlap.

--8<-- "snippets/source-target.txt"

```mermaid
graph TD
  A[Features for each observation] --> B[Estimate group membership out of fold]
  B --> C[Calculate overlap weights]
  C --> D[Check effective sample size]
  D -->|Enough information| E[Read weighted result]
  D -->|Too little information| F[Stop: result has low precision]
```

## 1. What common support and weights do

- **Common support (covariate overlap):** feature profiles represented in both groups.
- **Group probability:** an estimate of $P(\text{target}\mid x)$ from a domain classifier: the probability that a profile belongs to the group under review, given its features.
- **`.overlap()`:** turns these group probabilities into weights. It gives less influence to profiles that are rare in the other group and returns a weighted copy of the test. Call that copy to run the test.
- **ESS:** Kish effective sample size. It summarizes the concentration of the weights as the size of an equally weighted sample with similar weight variation. It is a diagnostic, not a literal count of observations. Check `.ess` on the weighted test before interpreting its p-value.

## 2. Estimate group probabilities carefully

If group probabilities are wrong, the weights will also be wrong. A feature that directly defines the split can let the classifier identify group membership too easily. That can make the groups look less comparable than they are.

1. Leave out features that directly define the comparison.
2. Fit the group classifier on the remaining features.
3. Calibrate its probabilities out of sample or out of fold, so each case is left out when its probability is estimated.
4. Use `CalibratedClassifierCV` with `cross_val_predict` for this workflow.
5. Match the probabilities to the target-group share expected by `.overlap()`. By default, it uses the group sizes in the arrays.
6. If calibration used a different group share, adjust the odds before calling `.overlap()`.
7. Use the probabilities to create weights; keep the measure being tested separate.

The [weighting guide](../how-to/weight-for-common-support.md) walks through these steps with a real dataset.

## 3. Check how much information remains

Weighting can make the groups more comparable, but it can also leave only a small amount of useful information. Check `.ess` before reading the p-value. Low ESS means less precision, not evidence that the groups are similar. See [API: Weighting](../reference/weighting.md) for the details.

## 4. What the weighted test tells you

`.overlap()` does not change how the test creates its permutation comparison. It keeps values and weights fixed and permutes group labels. The weights change how much each observation contributes, giving more influence to shared profiles. The result asks whether the selected rank or tail-weighted contrast remains in the region of covariate overlap.

## Next steps

1. Follow [Weight for common support](../how-to/weight-for-common-support.md) to run the analysis.
2. Revisit [Monitor model scores](../tutorials/monitor-credit.md) for the original group comparison.

--8<-- "snippets/abbreviations.txt"
