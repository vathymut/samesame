from __future__ import annotations

import numpy as np
import pytest

import samesame as ss

TWO_SAMPLE_HOLDERS = (ss.MannWhitneyU, ss.Dsos)
PAIRED_HOLDERS = (ss.DeLong, ss.Venkatraman)


def labels_array() -> np.ndarray:
    return np.array([0, 0, 0, 1, 1, 1])


def good_scores() -> np.ndarray:
    return np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])


def bad_scores() -> np.ndarray:
    return np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])


def tiny_pair() -> tuple[np.ndarray, np.ndarray]:
    """Return a tiny candidate and reference pair."""
    return np.array([0.4, 0.5]), np.array([0.1, 0.2])


def overlap_pair() -> tuple[np.ndarray, np.ndarray]:
    """Return a tiny candidate and reference pair with partial overlap."""
    return np.array([0.3, 0.9]), np.array([0.1, 0.7])


def tiny_probabilities() -> tuple[np.ndarray, np.ndarray]:
    """Return candidate and reference group probabilities."""
    return np.array([0.6, 0.75]), np.array([0.25, 0.4])


def tiny_paired() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return labels and paired candidate and reference scores."""
    return (
        np.array([0, 0, 1]),
        np.array([0.1, 0.2, 0.3]),
        np.array([0.3, 0.2, 0.1]),
    )


def model_scores(size: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return labels and two scorer arrays with both outcome classes."""
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 2, size=size)
    labels[:2] = [0, 1]
    return labels, rng.normal(size=size), rng.normal(size=size)


def assert_permutation_option_guards(holder) -> None:
    """Check that permutation options are validated on run."""
    with pytest.raises(ValueError, match="n_permutations"):
        holder.permutation(n_permutations=0)
    with pytest.raises(ValueError, match="n_permutations"):
        holder.permutation(n_permutations=-5)
    with pytest.raises(ValueError, match="batch"):
        holder.permutation(batch=0)
    with pytest.raises(ValueError, match="batch"):
        holder.permutation(batch=-1)
