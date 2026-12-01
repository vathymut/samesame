# Paired AUROC versus shape

**Purpose:** explain why AUROC gap and shape gap need separate tests.
**Read this when:** you compare two models on shared labels.
**Prerequisites:** both models must score the same labeled observations. [Compare models](../tutorials/compare-scorers.md) walks through that setup.

A higher AUROC means better ranking on average. The same AUROC does not mean the same curve. One model can win low while the other wins high, so averages tie while shapes differ. Test the gap you would act on.

## 1. What each paired test targets

`DeLong` compares two AUROC values.
`Venkatraman` compares two full ROC curves.
Use `DeLong` to name the better model.
Use `Venkatraman` to flag any shape difference.

| | `DeLong` | `Venkatraman` |
|---|---|---|
| Question | Is candidate AUROC different from reference AUROC? | Do the paired curves differ in shape? |
| `statistic` | `AUROC(candidate) - AUROC(reference)` | Non-negative summed curve gap |
| Direction | Caller selects `greater`, `less`, or `two-sided` | Always `two-sided` |
| Use when | Higher AUROC warrants action | Any shape change warrants review |
| Blind spot | It misses crossing curves with equal AUROC | It does not name the better model |

Equal AUROC values do not mean identical curves. Do not read a small `Venkatraman` p-value as higher AUROC. Compare AUROC values with `DeLong`. Compare shapes with `Venkatraman`.

![Two crossing ROC curves with tied AUROC but different shapes.](../assets/crossing-rocs.svg)

Candidate wins at low FPR while reference wins high. Similar averages hide the shape split.

## 2. Same swap idea, different question

Paired tests share one null structure. Labels stay fixed. Unordered score pairs stay fixed. The null swaps candidate and reference within each observation. Only the question changes.

1. Hold labels fixed in both tests.
2. Hold unordered pairs fixed in both tests.
3. Swap models within each observation.
4. Run the tests as separate questions.

`DeLong` uses normal theory by default. `Venkatraman` uses permutation by default. See [API Testing](../reference/testing.md) for `extra` fields and [Report a result](../how-to/report-a-result.md) for `seed` and `n_permutations`.

Tie on rank can still hide a shape gap. Test the gap you would act on.

## Next steps

1. Run [Compare models](../tutorials/compare-scorers.md).
2. Run [Monitor model scores](../tutorials/monitor-credit.md).
3. Read [API Testing](../reference/testing.md).

## References

- DeLong, DeLong, and Clarke-Pearson, “Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach,” *Biometrics*, 1988.
- Sun and Xu, “Fast Implementation of DeLong’s Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves,” *IEEE Signal Processing Letters*, 2014.
- Venkatraman and Begg, “A Distribution-Free Procedure for Comparing Receiver Operating Characteristic Curves from a Paired Experiment,” *Biometrika*, 1996. This package uses average midranks without jitter.

--8<-- "snippets/abbreviations.txt"
