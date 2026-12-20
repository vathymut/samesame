"""Paired-test numerics: DeLong covariance and Venkatraman gap.

This module owns the paired AUROC difference, its asymptotic variance,
and the vectorized swap nulls. It has no two-sample pooling logic.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from ._rank_stats import auroc_from_ranks, case_counts
from ._types import VectorStat


def counts_le(sorted_ranks: NDArray[np.float64], thresholds: NDArray) -> NDArray:
    """Return counts of ranks at or below each threshold.

    Counts use ``<=`` on sorted midranks. This matches
    ``searchsorted(..., side="right")`` for one batch.
    """
    # Chunked by the caller to bound (batch, ranks, thresholds) memory.
    return (sorted_ranks[:, :, None] <= thresholds).sum(axis=1)


def delong_diff_and_z(
    labels: NDArray[np.int_],
    candidate: NDArray[np.float64],
    reference: NDArray[np.float64],
) -> tuple[float, float]:
    """Return the observed DeLong ``(difference, z-score)``.

    A non-finite or non-positive variance returns ``z=0`` when the AUROCs
    are equal, or an infinite ``z`` with the sign of ``diff``.
    """
    pos = labels == 1
    m, n = case_counts(pos)
    cand_auc = float(auroc_from_ranks(rankdata(candidate), pos))
    ref_auc = float(auroc_from_ranks(rankdata(reference), pos))
    order = np.argsort(-labels, kind="stable")
    stacked = np.vstack((candidate, reference))[:, order]
    tx = rankdata(stacked[:, :m], axis=-1)
    ty = rankdata(stacked[:, m:], axis=-1)
    tz = rankdata(stacked, axis=-1)
    v_pos = (tz[:, :m] - tx) / n
    v_neg = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v_pos) / m + np.cov(v_neg) / n
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    diff = cand_auc - ref_auc
    if not np.isfinite(var) or var <= 0.0:
        z = 0.0 if diff == 0.0 else float(np.inf * np.sign(diff))
    else:
        z = diff / float(np.sqrt(var))
    return diff, z


def delong_vec_stat(pos: NDArray[np.bool_]) -> VectorStat:
    """Return the vectorized paired AUROC difference."""

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        rc = rankdata(np.asarray(samples[0]), axis=-1)
        rd = rankdata(np.asarray(samples[1]), axis=-1)
        return auroc_from_ranks(rc, pos) - auroc_from_ranks(rd, pos)

    return vec_stat


def venkatraman_vec_stat(pos: NDArray[np.bool_]) -> VectorStat:
    """Return the vectorized ROC-curve gap."""
    neg = ~pos
    m, n = case_counts(pos)
    thresholds = np.arange(1, m + n + 1)

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        candidate = np.asarray(samples[0])
        reference = np.asarray(samples[1])
        scalar = candidate.ndim == 1
        if scalar:
            candidate = np.atleast_2d(candidate)
            reference = np.atleast_2d(reference)
        r_ranks = rankdata(candidate, axis=-1)
        s_ranks = rankdata(reference, axis=-1)
        r_cases = np.sort(r_ranks[:, pos], axis=1)
        r_controls = np.sort(r_ranks[:, neg], axis=1)
        s_cases = np.sort(s_ranks[:, pos], axis=1)
        s_controls = np.sort(s_ranks[:, neg], axis=1)
        total = candidate.shape[0]
        # Bound (batch, ranks, thresholds) temporaries. Full broadcasting
        # over 9999 resamples can exceed memory for large samples.
        per_row = max(1, max(m, n) * thresholds.size)
        chunk = max(1, min(total, 5_000_000 // per_row))
        out = np.empty(total, dtype=float)
        for start in range(0, total, chunk):
            stop = min(total, chunk + start)
            r_fn = counts_le(r_cases[start:stop], thresholds)
            r_fp = n - counts_le(r_controls[start:stop], thresholds)
            s_fn = counts_le(s_cases[start:stop], thresholds)
            s_fp = n - counts_le(s_controls[start:stop], thresholds)
            out[start:stop] = np.abs((s_fn + s_fp) - (r_fn + r_fp)).sum(axis=1)
        return np.asarray(out[0]) if scalar else out

    return vec_stat
