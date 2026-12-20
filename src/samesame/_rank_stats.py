"""Rank machinery for two-sample tests.

This module owns tie-group masses, AUROC from average ranks, and the
vectorized two-sample nulls. It has no paired-test logic.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid

from ._types import VectorStat


def grouped_masses(
    y: NDArray,
    order: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
    ends: NDArray[np.int_],
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Return tie-group masses and totals for each label.

    The return is ``(positive_groups, negative_groups, positive_total,
    negative_total)``.
    """
    ys = np.take(np.asarray(y), order, axis=-1)
    if weight_sorted is None:
        positive, negative = ys, 1 - ys
    else:
        positive, negative = ys * weight_sorted, (1 - ys) * weight_sorted
    starts = np.concatenate((np.zeros(1, dtype=ends.dtype), ends[:-1] + 1))
    return (
        np.add.reduceat(positive, starts, axis=-1),
        np.add.reduceat(negative, starts, axis=-1),
        positive.sum(axis=-1),
        negative.sum(axis=-1),
    )


def leading_zero_cumsum(values: NDArray) -> NDArray:
    """Return a cumulative sum with a leading zero column."""
    zero = np.zeros((*values.shape[:-1], 1), dtype=values.dtype)
    return np.concatenate((zero, np.cumsum(values, axis=-1)), axis=-1)


def case_counts(pos: NDArray[np.bool_]) -> tuple[int, int]:
    """Return case and control counts from the case mask."""
    m = int(pos.sum())
    return m, int(pos.size) - m


def auroc_from_ranks(
    ranks: NDArray[np.float64],
    pos: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return AUROC from average ranks of one scorer."""
    m, n = case_counts(pos)
    base = m * (m + 1.0) / 2.0
    return np.asarray((ranks[..., pos].sum(axis=-1) - base) / (m * n))


def rank_shift_null(
    order: NDArray[np.int_],
    ends: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> VectorStat:
    """Return the vectorized AUROC null for ``permutation_test``."""

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        positive, negative, positive_total, negative_total = grouped_masses(
            samples[0], order, weight_sorted, ends
        )
        cum_q = leading_zero_cumsum(negative[..., :-1])
        num = (positive * (cum_q + 0.5 * negative)).sum(axis=-1)
        den = positive_total * negative_total
        return np.asarray(num / den)

    return vec_stat


def dsos_null(
    order: NDArray[np.int_],
    ends: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> VectorStat:
    """Return the vectorized tail-AUC null for ``permutation_test``."""

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        positive, negative, positive_total, negative_total = grouped_masses(
            samples[0], order, weight_sorted, ends
        )
        tot_p = positive_total[..., None]
        tot_q = negative_total[..., None]
        tpr = leading_zero_cumsum(positive) / tot_p
        fpr = leading_zero_cumsum(negative) / tot_q
        return np.asarray(trapezoid(tpr * (1.0 - fpr) ** 2, fpr, axis=-1))

    return vec_stat
