from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    assert_permutation_option_guards,
    model_scores,
    overlap_pair,
    tiny_probabilities,
)
from sklearn.metrics import roc_auc_score

import samesame as ss


def test_two_sample_permutation_contract() -> None:
    rng = np.random.default_rng(321_654)
    reference = rng.normal(0.0, 1.0, size=300)
    candidate = rng.normal(0.35, 1.0, size=300)
    r_shift = ss.rank_shift(candidate, reference, seed=42, n_permutations=16)
    assert isinstance(r_shift, ss.TestResult)
    assert r_shift.test_id == "rank_shift"
    assert r_shift.method == "permutation"
    assert r_shift.alternative == "two-sided"
    assert r_shift == ss.rank_shift(
        candidate,
        reference,
        seed=np.random.default_rng(42),
        n_permutations=16,
    )
    # rank_shift is directional like auroc_difference: greater/less select the tail.
    r_greater = ss.rank_shift(
        candidate, reference, alternative="greater", seed=42, n_permutations=16
    )
    assert r_greater.alternative == "greater"
    assert r_greater.statistic == pytest.approx(r_shift.statistic)
    assert (
        ss.rank_shift(
            candidate, reference, alternative="less", seed=42, n_permutations=16
        ).alternative
        == "less"
    )
    with pytest.raises(ValueError, match="alternative"):
        ss.rank_shift(candidate, reference, alternative="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be str"):
        ss.rank_shift(candidate, reference, alternative=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ss.rank_shift(candidate, reference, method=object())  # type: ignore[call-arg]

    r_adverse = ss.adverse_shift(candidate, reference, seed=42, n_permutations=16)
    assert r_adverse.test_id == "adverse_shift"
    assert r_adverse.method == "permutation"
    assert r_adverse.alternative == "greater"
    assert 0.0 < r_adverse.pvalue <= 1.0
    assert (
        ss.adverse_shift(candidate, reference, seed=42, n_permutations=16) == r_adverse
    )
    # Results carry no resampling payload.
    assert "shape=" not in repr(r_adverse)
    # adverse_shift is one-sided by design: no alternative parameter.
    with pytest.raises(TypeError):
        ss.adverse_shift(
            candidate, reference, alternative="greater", seed=42, n_permutations=16
        )  # type: ignore[call-arg]

    conf_ref = rng.normal(0.8, 0.08, size=250)
    conf_cand = rng.normal(0.55, 0.08, size=250)
    assert (
        ss.adverse_shift(-conf_cand, -conf_ref, seed=42, n_permutations=64).pvalue
        < 0.05
    )
    assert (
        ss.adverse_shift(conf_cand, conf_ref, seed=42, n_permutations=64).pvalue == 1.0
    )
    assert (
        ss.adverse_shift(-conf_ref, -conf_cand, seed=42, n_permutations=16).pvalue
        == 1.0
    )


def test_exact_enumeration() -> None:
    # Exact enumeration over all 6 permutations of 2 candidate vs 2 reference scores
    sep_ref, sep_cand = np.array([0.1, 0.2]), np.array([0.8, 0.9])
    r = ss.rank_shift(sep_cand, sep_ref, n_permutations=100)
    assert r.pvalue == pytest.approx(2 / 6) and r.statistic == pytest.approx(1.0)
    r = ss.adverse_shift(sep_cand, sep_ref, n_permutations=100)
    assert r.pvalue == pytest.approx(1 / 6) and 0.0 < r.statistic <= 1.0

    overlap_cand, overlap_ref = overlap_pair()
    # Full-grid tail integral (drop_intermediate=False): 2 of 6 labelings
    # score >= observed.
    assert ss.adverse_shift(
        overlap_cand, overlap_ref, n_permutations=100
    ).pvalue == pytest.approx(2 / 6)


def test_overlap_weights() -> None:
    overlap_cand, overlap_ref = overlap_pair()
    # Overlap-only weighting: p's chosen so density ratios equal the
    # interior weights [0.2, 1.8] / [1.8, 0.2] (down-weight separated pair).
    p_ref = np.array([0.2 / 1.2, 1.8 / 2.8])
    p_cand = np.array([1.0 / 2.8, 1.0 / 1.2])
    weights = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.0)
    for func in (ss.rank_shift, ss.adverse_shift):
        func(overlap_cand, overlap_ref, overlap_weights=weights)
    candidate_ess, _ = weights.ess
    assert candidate_ess < 2.0
    assert ss.adverse_shift(
        overlap_cand, overlap_ref, overlap_weights=weights, n_permutations=100
    ).pvalue == pytest.approx(5 / 6)


def test_uniform_weights_match_unweighted() -> None:
    ref_grid = np.linspace(0.0, 1.0, 30)
    cand_grid = np.linspace(0.15, 1.15, 30)
    uniform_weights = ss.OverlapWeights.from_probs(
        np.full(30, 0.5), np.full(30, 0.5), shrinkage=1.0
    )
    assert uniform_weights.candidate == pytest.approx(np.ones(30))
    assert uniform_weights.reference == pytest.approx(np.ones(30))
    assert uniform_weights.ess == (30.0, 30.0)
    skewed_weights = ss.OverlapWeights.from_probs(
        np.linspace(0.05, 0.95, 30), np.linspace(0.05, 0.95, 30)
    )
    base_shift = ss.rank_shift(cand_grid, ref_grid, seed=42, n_permutations=64)
    assert base_shift == ss.rank_shift(
        cand_grid, ref_grid, overlap_weights=uniform_weights, seed=42, n_permutations=64
    )
    assert base_shift != ss.rank_shift(
        cand_grid, ref_grid, overlap_weights=skewed_weights, seed=42, n_permutations=64
    )

    base_harm = ss.adverse_shift(cand_grid, ref_grid, seed=42, n_permutations=64)
    assert base_harm == ss.adverse_shift(
        cand_grid, ref_grid, overlap_weights=uniform_weights, seed=42, n_permutations=64
    )
    skewed_harm = ss.adverse_shift(
        cand_grid, ref_grid, overlap_weights=skewed_weights, seed=42, n_permutations=64
    )
    assert base_harm.pvalue < skewed_harm.pvalue


def test_ess_and_shrinkage() -> None:
    # ESS travels with the weights; shrinkage blends toward uniform.
    p_cand, p_ref = tiny_probabilities()
    full = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.0)
    assert tuple(full.ess) == pytest.approx((1.8, 1.8))
    half = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.5)
    assert tuple(half.ess) == pytest.approx((1.8989, 1.8989), abs=1e-4)
    with pytest.warns(UserWarning, match="clipped"):
        bounded = ss.OverlapWeights.from_probs(
            np.array([0.5, 1.0]), np.array([0.0, 0.5]), shrinkage=0.0
        )
    assert tuple(bounded.ess) == pytest.approx((1.0, 1.0), abs=1e-4)
    assert min(bounded.ess) == pytest.approx(1.0, abs=1e-4)


def test_rank_shift_auroc() -> None:
    labels, s1, _ = model_scores()
    a1 = roc_auc_score(labels, s1)
    plain = ss.rank_shift(s1[labels == 1], s1[labels == 0], seed=42, n_permutations=64)
    assert plain.test_id == "rank_shift"
    assert plain.method == "permutation"
    assert plain.statistic == pytest.approx(a1)
    # Batching does not change the result.
    batched = ss.rank_shift(
        s1[labels == 1], s1[labels == 0], seed=42, n_permutations=64, batch=16
    )
    assert batched == plain
    adverse_result = ss.adverse_shift(
        s1[labels == 1], s1[labels == 0], seed=42, n_permutations=64, batch=16
    )
    assert isinstance(adverse_result, ss.TestResult)


@pytest.mark.parametrize("func", [ss.rank_shift, ss.adverse_shift])
def test_invalid_inputs_two_sample(func) -> None:
    reference = np.array([0.1, 0.2])
    # Fail fast at call time: 2-D, NaN, empty, and uncoercible inputs.
    with pytest.raises(ValueError):
        func(np.ones((2, 1)), reference)
    with pytest.raises(ValueError):
        func(np.array([0.1, np.nan, 0.3]), reference)
    with pytest.raises(ValueError):
        func(np.array([]), reference)
    with pytest.raises(ValueError):
        func("abc", reference)  # type: ignore[arg-type]
    # Permutation options are validated on run.
    assert_permutation_option_guards(
        lambda **kwargs: func(np.array([0.4, 0.5]), reference, **kwargs)
    )
    # Seed defaults to 0 for repeatable runs.
    assert func(np.array([0.4, 0.5]), reference, n_permutations=16) == func(
        np.array([0.4, 0.5]), reference, n_permutations=16
    )
