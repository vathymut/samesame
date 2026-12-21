# Weight for overlap

Use overlap weights when two groups have some feature profiles in common and
you want to compare scores over that shared support. Weights give less
influence to profiles that are rare in the other group. They cannot create
overlap where none exists.

Estimate calibrated group probabilities out of fold. Pass
`P(candidate | x)` for the candidate rows as `p_candidate` and for the
reference rows as `p_reference`. These probabilities are not the scores under
test.

Build weights with
`OverlapWeights.from_probs(p_candidate, p_reference, shrinkage=0.5)`. The
default shrinkage gives symmetric overlap weights; `0.0` uses the full density
ratio, and `1.0` gives equal weights.

Check `weights.ess` before you interpret a weighted p-value. It returns Kish
effective sizes as `(candidate, reference)`. A small effective size means that
few profiles carry most of the weight, so the comparison has little support.

Pass the object to `rank_shift` or `adverse_shift` with `overlap_weights=`. The
test keeps the weights fixed during permutation. The p-value does not account
for uncertainty in the estimated probabilities. It is not a test of covariate
balance and not a causal effect estimate.

Run the overlap check on the Prosper cohorts in [tutorial Act 2](../tutorials/prosper-credit-case-study.md#act-2).
See the [`OverlapWeights`](../reference/api.md#samesame.OverlapWeights) API entry
for the formula and validation rules.
