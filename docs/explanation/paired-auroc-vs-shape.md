# Paired AUROC versus shape

**Purpose:** explain why AUROC gap and shape gap need separate tests.
**Read this when:** you compare two scorers on shared labels.
**Prerequisites:** read [Before you test](../get-started/before-you-test.md) first. It defines paired inputs and `seed`.

A higher AUROC means better ranking on average.
The same AUROC does not mean the same curve.
One scorer can win at low false positive rate.
The other scorer can win at high false positive rate.
Average performance then ties. Shapes still differ.
Test the gap you care about.

## 1. What each paired test targets

`DeLong` compares two AUROC values.
`Venkatraman` compares two full ROC curves.
Use `DeLong` to name the better scorer.
Use `Venkatraman` to flag any shape difference.

| | `DeLong` | `Venkatraman` |
|---|---|---|
| Question | Is candidate AUROC different from reference AUROC? | Do the paired curves differ in shape? |
| `statistic` | `AUROC(candidate) - AUROC(reference)` | Non-negative summed curve gap |
| Direction | Caller selects `greater`, `less`, or `two-sided` | Always `two-sided` |
| Use when | Higher AUROC warrants action | Any shape change warrants review |
| Blind spot | It misses crossing curves with equal AUROC | It does not name the better scorer |

Equal AUROC values do not indicate identical curves.
Do not read a small `Venkatraman` p-value as higher AUROC.
Compare AUROC values with `DeLong`.

## 2. Same swap idea, different question

Paired tests share one null structure.
Labels stay fixed.
Unordered score pairs stay fixed.
The null swaps candidate and reference within each observation.

1. Hold labels fixed in both tests.
2. Hold unordered pairs fixed in both tests.
3. Swap scorers within each observation.
4. Run the tests as separate questions.

`DeLong` uses normal theory by default.
It stores per-scorer AUROC values in `extra["auroc"]`.
It stores `se` and `z` in `extra`.
`Venkatraman` uses permutation by default.
It stores the read-only null in `extra["null"]`.
It stores per-scorer AUROC values in `extra["auroc"]`.
Fix `seed` and `n_permutations` for each permutation test.
Report both with the result.

## Next steps

1. Run [Compare scorers](../get-started/compare-scorers.md).
2. Run [Monitor model scores](../get-started/monitor-credit.md).
3. Read [API Testing](../api/testing.md).

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.
