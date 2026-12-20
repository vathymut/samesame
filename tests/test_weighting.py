from __future__ import annotations

import numpy as np
import pytest
from conftest import tiny_pair, tiny_probabilities

import samesame as ss


def test_overlap_weights_validate() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    p_cand, p_ref = tiny_probabilities()
    weights = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.5)
    # overlap_weights is keyword-only.
    with pytest.raises(TypeError):
        ss.rank_shift(tiny_cand, tiny_ref, weights)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ss.rank_shift(
            tiny_cand, tiny_ref, overlap_weights=(weights.candidate, weights.reference)
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ss.adverse_shift(tiny_cand, tiny_ref, overlap_weights="bad")  # type: ignore[arg-type]
    # Lengths must match the samples.
    with pytest.raises(ValueError, match="length"):
        ss.rank_shift(
            tiny_cand,
            tiny_ref,
            overlap_weights=ss.OverlapWeights(np.array([1.0]), np.array([1.0, 1.0])),
        )


def test_from_probs() -> None:
    p_cand, p_ref = tiny_probabilities()
    default = ss.OverlapWeights.from_probs(p_cand, p_ref)
    explicit = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.5)
    assert default.candidate == pytest.approx(explicit.candidate)
    full = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.0)
    assert full.candidate != pytest.approx(default.candidate)
    assert isinstance(default, ss.OverlapWeights)
    assert default.candidate.shape == (2,)
    assert default.reference.shape == (2,)
    assert default.candidate.mean() == pytest.approx(1.0)
    candidate_ess, _ = default.ess
    assert candidate_ess == pytest.approx(1.8989, abs=1e-4)
    assert "shape=(2,)" in repr(default)
    # Boundary values warn and clip; outside [0, 1] raises.
    with pytest.warns(UserWarning, match="clipped"):
        ss.OverlapWeights.from_probs(np.array([0.0, 0.5]), p_ref)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ss.OverlapWeights.from_probs(np.array([1.5, 0.5]), p_ref)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ss.OverlapWeights.from_probs(p_cand, np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match="shrinkage"):
        ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=1.5)
    with pytest.raises(ValueError, match="eps"):
        ss.OverlapWeights.from_probs(p_cand, p_ref, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        ss.OverlapWeights.from_probs(p_cand, p_ref, eps=0.5)
    with pytest.raises(ValueError, match="1-D"):
        ss.OverlapWeights.from_probs(np.ones((2, 1)), p_ref)
    with pytest.raises(ValueError, match="empty"):
        ss.OverlapWeights.from_probs(np.array([]), p_ref)
    with pytest.raises(ValueError, match="finite"):
        ss.OverlapWeights.from_probs(np.array([0.5, np.nan]), p_ref)
    with pytest.raises(ValueError, match="finite"):
        ss.OverlapWeights.from_probs(p_cand, np.array([0.5, np.inf]))


def test_constructor_normalizes_to_mean_one() -> None:
    normalized = ss.OverlapWeights(np.array([2.0, 2.0]), np.array([5.0, 5.0]))
    assert normalized.candidate == pytest.approx(np.array([1.0, 1.0]))
    assert normalized.reference == pytest.approx(np.array([1.0, 1.0]))
    skewed = ss.OverlapWeights(np.array([0.5, 1.5]), np.array([1.0, 3.0]))
    assert skewed.candidate == pytest.approx(np.array([0.5, 1.5]))
    assert skewed.reference == pytest.approx(np.array([0.5, 1.5]))
    # Constructor validates and normalizes each group.
    with pytest.raises(ValueError, match="non-negative"):
        ss.OverlapWeights(np.array([-1.0, 1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="positive"):
        ss.OverlapWeights(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        ss.OverlapWeights(np.array([np.nan, 1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="1-D"):
        ss.OverlapWeights(np.ones((2, 1)), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="empty"):
        ss.OverlapWeights(np.array([]), np.array([1.0, 1.0]))


def test_overlap_ess() -> None:
    weights = ss.OverlapWeights(
        candidate=np.array([0.5, 1.5]), reference=np.array([1.0, 1.0])
    )
    assert isinstance(weights.ess, tuple)
    candidate_ess, reference_ess = weights.ess
    assert candidate_ess == pytest.approx(1.6)
    assert reference_ess == pytest.approx(2.0)
    assert weights.ess == pytest.approx((1.6, 2.0))
    assert min(weights.ess) == pytest.approx(1.6)
    assert max(weights.ess) == pytest.approx(2.0)
    assert candidate_ess / 2 == pytest.approx(0.8)
    assert reference_ess / 2 == pytest.approx(1.0)
    # Value equality compares arrays elementwise; hashing is disabled.
    same = ss.OverlapWeights(np.array([0.5, 1.5]), np.array([1.0, 1.0]))
    assert weights == same
    assert weights != ss.OverlapWeights(np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert weights != object()
    with pytest.raises(TypeError):
        hash(weights)


def test_weighted_function_runs() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    p_cand, p_ref = tiny_probabilities()
    weights = ss.OverlapWeights.from_probs(p_cand, p_ref, shrinkage=0.5)
    result = ss.rank_shift(
        tiny_cand, tiny_ref, overlap_weights=weights, seed=42, n_permutations=32
    )
    assert isinstance(result.statistic, float)
    assert (
        ss.rank_shift(
            tiny_cand, tiny_ref, overlap_weights=weights, seed=42, n_permutations=32
        )
        == result
    )
    candidate_ess, _ = weights.ess
    assert candidate_ess < 2.0
    # No ad-hoc weight path remains.
    with pytest.raises(TypeError):
        ss.rank_shift(tiny_cand, tiny_ref, seed=42, sample_weight=weights)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ss.adverse_shift(tiny_cand, tiny_ref, seed=42, sample_weight=weights)  # type: ignore[call-arg]
