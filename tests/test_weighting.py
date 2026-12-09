from __future__ import annotations

import numpy as np
import pytest
from conftest import tiny_pair, tiny_probabilities

import samesame as ss


def test_overlap_constructor() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    p_cand, p_ref = tiny_probabilities()
    weights = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.5)
    weighted = ss.MannWhitneyU(tiny_cand, tiny_ref, overlap_weights=weights)
    assert "weighted=True" in repr(weighted)
    assert not weights.candidate.flags.writeable
    # overlap_weights is keyword-only.
    with pytest.raises(TypeError):
        ss.MannWhitneyU(tiny_cand, tiny_ref, weights)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ss.MannWhitneyU(
            tiny_cand, tiny_ref, overlap_weights=(weights.candidate, weights.reference)
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ss.Dsos(tiny_cand, tiny_ref, overlap_weights="bad")  # type: ignore[arg-type]
    # Lengths must match the holder.
    with pytest.raises(ValueError, match="length"):
        ss.MannWhitneyU(
            tiny_cand,
            tiny_ref,
            overlap_weights=ss.Overlap(np.array([1.0]), np.array([1.0, 1.0])),
        )
    with pytest.raises(ValueError):
        ss.MannWhitneyU(
            np.array([0.1, 0.2]),
            tiny_ref,
            overlap_weights=ss.Overlap(np.ones((2, 1)), np.array([1.0, 1.0])),
        )
    with pytest.raises(ValueError):
        ss.MannWhitneyU(
            np.array([0.1, 0.2]),
            tiny_ref,
            overlap_weights=ss.Overlap(np.array([]), tiny_ref),
        )
    with pytest.raises(ValueError):
        ss.MannWhitneyU(
            np.array([0.1, 0.2]),
            tiny_ref,
            overlap_weights=ss.Overlap(np.array([0.5, np.nan]), tiny_ref),
        )


def test_from_probs() -> None:
    p_cand, p_ref = tiny_probabilities()
    default = ss.Overlap.from_probs(p_cand, p_ref)
    explicit = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.5)
    assert default.candidate == pytest.approx(explicit.candidate)
    full = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.0)
    assert full.candidate != pytest.approx(default.candidate)
    assert isinstance(default, ss.Overlap)
    assert default.candidate.shape == (2,)
    assert default.reference.shape == (2,)
    assert default.candidate.mean() == pytest.approx(1.0)
    candidate_ess, _ = default.ess
    assert candidate_ess == pytest.approx(1.8989, abs=1e-4)
    assert "shape=(2,)" in repr(default)
    # Boundary values warn and clip; outside [0, 1] raises.
    with pytest.warns(UserWarning, match="clipped"):
        ss.Overlap.from_probs(np.array([0.0, 0.5]), p_ref)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ss.Overlap.from_probs(np.array([1.5, 0.5]), p_ref)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ss.Overlap.from_probs(p_cand, np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match="shrinkage"):
        ss.Overlap.from_probs(p_cand, p_ref, shrinkage=1.5)
    with pytest.raises(ValueError, match="eps"):
        ss.Overlap.from_probs(p_cand, p_ref, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        ss.Overlap.from_probs(p_cand, p_ref, eps=0.5)
    with pytest.raises(ValueError, match="1-D"):
        ss.Overlap.from_probs(np.ones((2, 1)), p_ref)
    with pytest.raises(ValueError, match="empty"):
        ss.Overlap.from_probs(np.array([]), p_ref)
    with pytest.raises(ValueError, match="finite"):
        ss.Overlap.from_probs(np.array([0.5, np.nan]), p_ref)
    with pytest.raises(ValueError, match="finite"):
        ss.Overlap.from_probs(p_cand, np.array([0.5, np.inf]))


def test_overlap_ess() -> None:
    weights = ss.Overlap(candidate=np.array([0.5, 1.5]), reference=np.array([1.0, 1.0]))
    candidate_ess, reference_ess = weights.ess
    assert candidate_ess == pytest.approx(1.6)
    assert reference_ess == pytest.approx(2.0)
    assert min(weights.ess) == pytest.approx(1.6)
    assert max(weights.ess) == pytest.approx(2.0)
    assert candidate_ess / 2 == pytest.approx(0.8)
    assert reference_ess / 2 == pytest.approx(1.0)
    # Value equality compares arrays elementwise; hashing is disabled.
    same = ss.Overlap(np.array([0.5, 1.5]), np.array([1.0, 1.0]))
    assert weights == same
    assert weights != ss.Overlap(np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert weights != object()
    with pytest.raises(TypeError):
        hash(weights)
    # Overlap validates at construction.
    with pytest.raises(ValueError, match="positive"):
        ss.Overlap(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="non-negative"):
        ss.Overlap(np.array([-1.0, 1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        ss.Overlap(np.array([np.nan, 1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="1-D"):
        ss.Overlap(np.ones((2, 1)), np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="empty"):
        ss.Overlap(np.array([]), np.array([1.0, 1.0]))
    # Construction normalizes each group to mean one.
    normalized = ss.Overlap(np.array([2.0, 2.0]), np.array([5.0, 5.0]))
    assert normalized.candidate == pytest.approx(np.array([1.0, 1.0]))
    assert normalized.reference == pytest.approx(np.array([1.0, 1.0]))


def test_weighted_holder_runs() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    p_cand, p_ref = tiny_probabilities()
    holder = ss.MannWhitneyU(tiny_cand, tiny_ref)
    weights = ss.Overlap.from_probs(p_cand, p_ref, shrinkage=0.5)
    weighted = ss.MannWhitneyU(tiny_cand, tiny_ref, overlap_weights=weights)
    result = weighted.permutation(seed=42, n_permutations=32)
    assert result.statistic == pytest.approx(weighted.statistic)
    candidate_ess, _ = weights.ess
    assert candidate_ess < 2.0
    # No ad-hoc path remains.
    with pytest.raises(TypeError):
        holder.permutation(seed=42, sample_weight=weights)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        weighted.permutation(seed=42, sample_weight=weights)  # type: ignore[call-arg]
