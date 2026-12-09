# `Dsos`

Use `Dsos` when you have a measure linked to harm and want to check whether the `candidate` group has moved into its high-value range.

D-SOS was proposed as a test for non-negligible adverse shifts. It asks whether the candidate sample is worse off than the reference sample, not whether the two samples are equal. That distinction matters: a test of equal distributions can reject for a harmless change, and a cleaner candidate sample should not raise an alarm.

D-SOS narrows the question to the high-value tail of a score whose direction you chose. The R `dsos` vignette makes the case at length: tests of equal distributions are often too sensitive for machine-learning pipelines and raise false alarms for changes that do not matter.

| | |
|---|---|
| Question | Did `candidate` move into the high-value range you defined as harmful? |
| Inputs | `candidate` values under review; `reference` baseline values |
| Run | `.permutation(seed=..., n_permutations=..., batch=...)` |
| `statistic` | Tail-weighted AUC; this is not AUROC |
| `alternative` | `greater` |

```python
import numpy as np
import samesame as ss

candidate = np.array([0.30, 0.42, 0.55, 0.61])
reference = np.array([0.10, 0.22, 0.28, 0.35])

test = ss.Dsos(candidate, reference)
harm = test.permutation(
    seed=np.random.default_rng(12345),
    n_permutations=9999
)
print(f"{harm.pvalue:.3f} {harm.statistic:.4f}")
```

Expected output: `0.028 0.2949`.

`test.statistic` returns the observed tail-weighted AUC without resampling. Use it when you need the measure but not a p-value.

In this example, higher scores represent more harm. Choose the direction before testing: higher values must mean more harm. If lower values mean worse outcomes, reverse the sign. See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) for examples.

--8<-- "snippets/out-of-sample-warning.txt"

## Null and statistic

The test compares the observed tail-weighted AUC with results from shuffled group labels.

--8<-- "snippets/two-sample-permutation-null.txt"

The `greater` alternative counts larger statistics in the harmful direction as more extreme.

`statistic` integrates `TPR * (1 - FPR)^2` over the empirical ROC curve. It is between 0 and 1. Higher values mean stronger separation in the high-value tail: more of `candidate` falls above cutoffs that flag few `reference` cases. Because the test focuses on the tail, it may miss other kinds of change.

The D-SOS paper calls its statistic the weighted AUC (WAUC). This package reports a related tail-weighted form. The weights discount the safe, low-score region and shift attention to the high-score tail. They adapt to the reference distribution, so you do not set a cutoff or an equivalence margin. The paper calls this similar in spirit to a noninferiority test.

D-SOS is one-sided by design. A candidate sample with lower scores is evidence against adverse shift, so the test does not reject for a cleaner sample.

## What this does not establish

A small p-value does not establish real-world harm or a causal effect. A non-significant result does not show that the samples are equal or that no harm occurred. The test also does not identify which features caused the shift or compare average risk.

## Edge cases

- The empirical curve keeps every distinct threshold, and ties form groups, so no jitter is needed.
- `.permutation(...)` runs permutation inference.

## Weighting

Use overlap weights for common support. See [API: Weighting](weighting.md) for the formula, `Overlap.from_probs`, `Overlap`, and `weights.ess`. Pass `overlap_weights` to the constructor. Start unweighted; add weights for a defined overlap question.

## Also known as

- D-SOS, also written `dsos`
- Test for no adverse shift
- Weighted AUC (WAUC) in the R package `dsos`; this package reports a tail-weighted AUC

## Other implementations

- R [`dsos`](https://cran.r-project.org/web/packages/dsos/index.html) is the reference implementation. Its `pt_from_os`, `pt_oob`, `pt_refit`, `at_from_os`, and `wauc_from_os` functions cover permutation and asymptotic inference.
- The R package also provides a sequential Monte Carlo permutation test. This package implements permutation inference only.
- No Stata, Julia, or other Python implementation was found.
- The R package uses the terms *reference (training) sample* and *test (new) sample*. This package uses `reference` and `candidate` for the same two roles.

## Reference

Kamulete, V. M. (2022). *Test for non-negligible adverse shifts* (D-SOS). Proceedings of UAI, PMLR 180:959–968.

::: samesame.Dsos
    options:
      show_root_heading: true
      heading_level: 3
      inherited_members: [statistic]

## Next steps

- See [Benign vs harmful shift](../explanation/benign-vs-harmful-shift.md) to choose a measure and direction.
- Use [Monitor model scores](../tutorials/monitor-credit.md) for an example.
- See [API: Testing](testing.md) for reproducibility settings.
