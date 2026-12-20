"""Shared permutation engine."""

from __future__ import annotations

from typing import Literal

from numpy.typing import NDArray
from scipy.stats import permutation_test

from ._types import Alternative, Seed, VectorStat
from ._validation import check_positive_int


def run_permutation(
    samples: tuple[NDArray, ...],
    vec_stat: VectorStat,
    *,
    permutation_type: Literal["pairings", "samples"],
    alternative: Alternative,
    seed: Seed,
    n_permutations: int,
    batch: int | None,
) -> tuple[float, float]:
    """Run one SciPy permutation test and return ``(pvalue, statistic)``.

    This is the sole SciPy seam. Tests stub this function instead of
    ``scipy.stats.permutation_test``.
    """
    check_positive_int("n_permutations", n_permutations)
    if batch is not None:
        check_positive_int("batch", batch)
    expected = 1 if permutation_type == "pairings" else 2
    if len(samples) != expected:
        raise ValueError(
            f"{permutation_type} expects {expected} samples, got {len(samples)}"
        )
    res = permutation_test(
        samples,
        vec_stat,
        permutation_type=permutation_type,
        n_resamples=n_permutations,
        alternative=alternative,
        rng=seed,
        vectorized=True,
        batch=batch,
    )
    return float(res.pvalue), float(res.statistic)
