from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    TWO_SAMPLE_HOLDERS,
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
    mwu = ss.MannWhitneyU(candidate, reference)
    with pytest.raises(TypeError):
        ss.MannWhitneyU(candidate, reference, seed=42)  # type: ignore[call-arg]
    r_mwu = mwu.permutation(seed=42, n_permutations=16)
    assert isinstance(r_mwu, ss.TestResult)
    assert r_mwu.test_name == "Mann-Whitney U (permutation)"
    assert r_mwu.alternative == "two-sided"
    assert r_mwu == ss.MannWhitneyU(candidate, reference).permutation(
        seed=np.random.default_rng(42), n_permutations=16
    )
    with pytest.raises(TypeError):
        mwu.permutation(alternative="greater")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        mwu.permutation(method=object())  # type: ignore[call-arg]

    dsos_holder = ss.Dsos(candidate, reference)
    with pytest.raises(TypeError):
        ss.Dsos(candidate, reference, seed=42)  # type: ignore[call-arg]
    r_dsos = dsos_holder.permutation(seed=42, n_permutations=16)
    assert r_dsos.test_name == "D-SOS (permutation)"
    assert r_dsos.alternative == "greater"
    assert 0.0 < r_dsos.pvalue <= 1.0
    assert dsos_holder.permutation(seed=42, n_permutations=16) == r_dsos
    # Results carry no resampling payload.
    assert "shape=" not in repr(r_dsos)
    with pytest.raises(TypeError):
        dsos_holder.permutation(alternative="two-sided")  # type: ignore[call-arg]

    conf_ref = rng.normal(0.8, 0.08, size=250)
    conf_cand = rng.normal(0.55, 0.08, size=250)
    assert (
        ss.Dsos(-conf_cand, -conf_ref).permutation(seed=42, n_permutations=64).pvalue
        < 0.05
    )
    assert (
        ss.Dsos(conf_cand, conf_ref).permutation(seed=42, n_permutations=64).pvalue
        == 1.0
    )
    assert (
        ss.Dsos(-conf_ref, -conf_cand).permutation(seed=42, n_permutations=16).pvalue
        == 1.0
    )


def test_exact_enumeration() -> None:
    # Exact enumeration over all 6 permutations of 2 candidate vs 2 reference scores
    sep_ref, sep_cand = np.array([0.1, 0.2]), np.array([0.8, 0.9])
    r = ss.MannWhitneyU(sep_cand, sep_ref).permutation(n_permutations=100)
    assert r.pvalue == pytest.approx(2 / 6) and r.statistic == pytest.approx(1.0)
    r = ss.Dsos(sep_cand, sep_ref).permutation(n_permutations=100)
    assert r.pvalue == pytest.approx(1 / 6) and 0.0 < r.statistic <= 1.0

    overlap_cand, overlap_ref = overlap_pair()
    # Full-grid tail integral (drop_intermediate=False): 2 of 6 labelings
    # score >= observed.
    assert ss.Dsos(overlap_cand, overlap_ref).permutation(
        n_permutations=100
    ).pvalue == pytest.approx(2 / 6)


def test_overlap_weights() -> None:
    overlap_cand, overlap_ref = overlap_pair()
    # Overlap-only weighting: p's chosen so density ratios equal the
    # interior weights [0.2, 1.8] / [1.8, 0.2] (down-weight separated pair).
    p_ref = np.array([0.2 / 1.2, 1.8 / 2.8])
    p_cand = np.array([1.0 / 2.8, 1.0 / 1.2])
    weights = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.0)
    for cls in TWO_SAMPLE_HOLDERS:
        cls(overlap_cand, overlap_ref, overlap_weights=weights)
    candidate_ess, _ = weights.ess
    assert candidate_ess < 2.0
    assert ss.Dsos(overlap_cand, overlap_ref, overlap_weights=weights).permutation(
        n_permutations=100
    ).pvalue == pytest.approx(5 / 6)


def test_uniform_weights_match_unweighted() -> None:
    ref_grid = np.linspace(0.0, 1.0, 30)
    cand_grid = np.linspace(0.15, 1.15, 30)
    uniform_weights = ss.Overlap.from_probs(
        np.full(30, 0.5), np.full(30, 0.5), shrinkage=1.0
    )
    assert uniform_weights.candidate == pytest.approx(np.ones(30))
    assert uniform_weights.reference == pytest.approx(np.ones(30))
    two = ss.MannWhitneyU(cand_grid, ref_grid)
    uniform = ss.MannWhitneyU(cand_grid, ref_grid, overlap_weights=uniform_weights)
    assert uniform_weights.ess == (30.0, 30.0)
    skewed_weights = ss.Overlap.from_probs(
        np.linspace(0.05, 0.95, 30), np.linspace(0.05, 0.95, 30)
    )
    skewed = ss.MannWhitneyU(cand_grid, ref_grid, overlap_weights=skewed_weights)
    base_shift = two.permutation(seed=42, n_permutations=64)
    assert base_shift == uniform.permutation(seed=42, n_permutations=64)
    assert base_shift != skewed.permutation(seed=42, n_permutations=64)

    harm = ss.Dsos(cand_grid, ref_grid)
    base_harm = harm.permutation(seed=42, n_permutations=64)
    uniform_harm = ss.Dsos(cand_grid, ref_grid, overlap_weights=uniform_weights)
    assert base_harm == uniform_harm.permutation(seed=42, n_permutations=64)
    skewed_harm = ss.Dsos(cand_grid, ref_grid, overlap_weights=skewed_weights)
    assert base_harm.pvalue < skewed_harm.permutation(seed=42, n_permutations=64).pvalue


def test_ess_and_shrinkage() -> None:
    # ESS travels with the weights; shrinkage blends toward uniform.
    p_cand, p_ref = tiny_probabilities()
    full = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.0)
    assert full.ess == pytest.approx((1.8, 1.8))
    half = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.5)
    assert half.ess == pytest.approx((1.8989, 1.8989), abs=1e-4)
    with pytest.warns(UserWarning, match="clipped"):
        bounded = ss.Overlap.from_probs(
            np.array([0.5, 1.0]), np.array([0.0, 0.5]), shrinkage=0.0
        )
    assert bounded.ess == pytest.approx((1.0, 1.0), abs=1e-4)
    assert min(bounded.ess) == pytest.approx(1.0, abs=1e-4)


def test_mannwhitneyu_permutation() -> None:
    labels, s1, _ = model_scores()
    a1 = roc_auc_score(labels, s1)
    plain = ss.MannWhitneyU(s1[labels == 1], s1[labels == 0]).permutation(
        seed=42, n_permutations=64
    )
    assert plain.test_name == "Mann-Whitney U (permutation)"
    assert plain.statistic == pytest.approx(a1)
    # Batching does not change the result.
    batched = ss.MannWhitneyU(s1[labels == 1], s1[labels == 0]).permutation(
        seed=42, n_permutations=64, batch=16
    )
    assert batched == plain
    dsos_result = ss.Dsos(s1[labels == 1], s1[labels == 0]).permutation(
        seed=42, n_permutations=64, batch=16
    )
    assert isinstance(dsos_result, ss.TestResult)


@pytest.mark.parametrize("cls", TWO_SAMPLE_HOLDERS)
def test_invalid_inputs_two_sample(cls: type) -> None:
    reference = np.array([0.1, 0.2])
    # Fail fast at construction: 2-D, NaN, empty, and uncoercible inputs.
    with pytest.raises(ValueError):
        cls(np.ones((2, 1)), reference)
    with pytest.raises(ValueError):
        cls(np.array([0.1, np.nan, 0.3]), reference)
    with pytest.raises(ValueError):
        cls(np.array([]), reference)
    with pytest.raises(ValueError):
        cls("abc", reference)  # type: ignore[arg-type]
    # Constructors accept data only.
    with pytest.raises(TypeError):
        cls(reference, reference, n_permutations=10)  # type: ignore[call-arg]
    # Permutation options are validated on run.
    holder = cls(np.array([0.4, 0.5]), reference)
    assert_permutation_option_guards(holder)
    # Seed defaults to 0 for repeatable runs.
    assert holder.permutation(n_permutations=16) == holder.permutation(
        n_permutations=16
    )
