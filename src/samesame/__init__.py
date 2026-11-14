"""
Score-based source-versus-target monitoring.

Reduce each observation to one interpretable score and compare its
distribution between **source** (reference sample) and **target** (sample under
review). Use [`shift_pvalue`][samesame.shift_pvalue] to screen for rank-based
discrimination in either direction, or [`harm_pvalue`][samesame.harm_pvalue] to test
one-sided movement toward higher scores. Negate scores when lower values
mean more harm. When feature overlap between groups is thin,
[`domain_weights`][samesame.domain_weights] computes overlap weights from
calibrated ``P(target|x)`` estimates and [`ess`][samesame.ess] computes Kish's
effective sample size.

The permutation tests shuffle group labels while holding supplied scores and
weights fixed. Produce model-based scores and weights out of sample or out of
fold; in-sample predictions on the tested observations invalidate the test.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from scipy.stats import permutation_test
from sklearn.metrics import roc_curve

__all__ = [
    "domain_weights",
    "ess",
    "harm_pvalue",
    "shift_pvalue",
]


def _permutation_pvalue(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    test: Literal["shift", "harm"],
    n_resamples: int,
    rng: np.random.Generator | int | None,
    weights: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
) -> float:
    if any(
        a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() for a in (source, target)
    ):
        raise ValueError("source and target must be non-empty finite 1-D arrays.")
    if weights is not None:
        if (weights[0].shape, weights[1].shape) != (source.shape, target.shape):
            raise ValueError("weights shapes must match source and target.")
        ess(weights[0])
        ess(weights[1])
    scores = np.concatenate((source, target))
    sample_weight = None if weights is None else np.concatenate(weights)
    labels = np.repeat([0, 1], [source.size, target.size])

    def stat(y: NDArray[np.int_]) -> float:
        fpr, tpr, _ = roc_curve(y, scores, sample_weight=sample_weight)
        return float(
            trapezoid(y=tpr * (1.0 - fpr) ** 2 if test == "harm" else tpr, x=fpr)
        )

    return float(
        permutation_test(
            (labels,),
            stat,
            permutation_type="pairings",
            n_resamples=n_resamples,
            alternative="greater" if test == "harm" else "two-sided",
            rng=rng,
            vectorized=False,
        ).pvalue
    )


def shift_pvalue(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    n_resamples: int = 9999,
    rng: np.random.Generator | int | None = None,
    weights: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> float:
    """
    Two-sided ROC AUC permutation test for rank-based discrimination.

    Computes the empirical area under the receiver operating characteristic
    curve (ROC AUC) with ``source`` labeled ``0`` and ``target`` labeled ``1``.
    An AUC above ``0.5`` indicates that ``target`` scores tend to rank higher
    than ``source`` scores; below ``0.5`` indicates that they tend to rank
    lower. The test permutes group labels while holding scores and ``weights``
    fixed; produce any model-based scores or weights out of sample or out of
    fold.

    Parameters
    ----------
    source : NDArray[np.float64]
        1-D array of scores for the reference sample.
    target : NDArray[np.float64]
        1-D array of scores for the sample under review, on the same scale as
        ``source``.
    n_resamples : int, optional
        Maximum number of label permutations (default ``9999``); SciPy
        enumerates all permutations when feasible.
    rng : np.random.Generator | int | None, optional
        Random number generator or seed; omit for a fresh generator.
    weights : tuple[NDArray[np.float64], NDArray[np.float64]] | None, optional
        Per-observation ``(w_source, w_target)`` importance weights, such as
        those from [`domain_weights`][samesame.domain_weights]; each array must
        match the corresponding sample's shape.

    Returns
    -------
    float
        Two-sided permutation p-value. SciPy enumerates all label permutations
        when feasible and otherwise applies ``+1`` smoothing to the Monte Carlo
        estimate.

    Raises
    ------
    ValueError
        If ``source`` or ``target`` is not a non-empty finite 1-D array,
        ``n_resamples`` is not a positive integer, or ``weights`` shapes do not
        match or contain negative, non-finite, or all-zero values.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> rng = np.random.default_rng(12345)
    >>> source = rng.normal(0, 1, size=300)
    >>> target = rng.normal(0.6, 1, size=300)
    >>> ss.shift_pvalue(source, target, rng=rng) < 0.01
    True
    """
    return _permutation_pvalue(
        source,
        target,
        test="shift",
        n_resamples=n_resamples,
        rng=rng,
        weights=weights,
    )


def harm_pvalue(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    n_resamples: int = 9999,
    rng: np.random.Generator | int | None = None,
    weights: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> float:
    """
    One-sided weighted-AUC permutation test for movement toward higher scores.

    Integrates ``TPR(t) * (1 - FPR(t))²`` with respect to ``FPR(t)`` over the
    empirical ROC curve (``source`` labeled ``0``, ``target`` labeled ``1``),
    giving largest weight to high thresholds that ``source`` rarely exceeds.
    Negate scores when lower values mean more harm. The
    test permutes group labels while holding scores and ``weights`` fixed;
    produce any model-based scores or weights out of sample or out of fold.

    Parameters
    ----------
    source : NDArray[np.float64]
        1-D array of scores for the reference sample, oriented so higher values
        mean more harm.
    target : NDArray[np.float64]
        1-D array of scores for the sample under review, on the same scale as
        ``source``.
    n_resamples : int, optional
        Maximum number of label permutations (default ``9999``); SciPy
        enumerates all permutations when feasible.
    rng : np.random.Generator | int | None, optional
        Random number generator or seed; omit for a fresh generator.
    weights : tuple[NDArray[np.float64], NDArray[np.float64]] | None, optional
        Per-observation ``(w_source, w_target)`` importance weights, such as
        those from [`domain_weights`][samesame.domain_weights]; each array must
        match the corresponding sample's shape.

    Returns
    -------
    float
        One-sided permutation p-value. SciPy enumerates all label permutations
        when feasible and otherwise applies ``+1`` smoothing to the Monte Carlo
        estimate.

    Raises
    ------
    ValueError
        If ``source`` or ``target`` is not a non-empty finite 1-D array,
        ``n_resamples`` is not a positive integer, or ``weights`` shapes do not
        match or contain negative, non-finite, or all-zero values.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> rng = np.random.default_rng(12345)
    >>> source = rng.normal(0.20, 0.07, size=300)
    >>> target = rng.normal(0.28, 0.07, size=300)
    >>> ss.harm_pvalue(source, target, rng=rng) < 0.05
    True
    """
    return _permutation_pvalue(
        source,
        target,
        test="harm",
        n_resamples=n_resamples,
        rng=rng,
        weights=weights,
    )


def ess(weights: NDArray[np.float64]) -> float:
    """
    Compute Kish's effective sample size ``(sum w)² / sum w²``.

    Equal weights give ESS equal to the sample size; concentrated weights
    give a smaller ESS.

    Parameters
    ----------
    weights : NDArray[np.float64]
        Non-empty 1-D array of finite, non-negative importance weights for one
        group, with a positive sum.

    Returns
    -------
    float
        Kish's effective sample size.

    Raises
    ------
    ValueError
        If ``weights`` is not a non-empty 1-D array of finite, non-negative
        values with a positive sum.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> w_source, _ = ss.domain_weights(np.array([0.25, 0.4]), np.array([0.6, 0.75]))
    >>> round(ss.ess(w_source), 4)
    1.8989
    """
    if (
        weights.ndim != 1
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
        or not (weights.sum() > 0.0)
    ):
        raise ValueError(
            "weights must be a non-empty 1-D array of finite, non-negative "
            "values with a positive sum."
        )
    return float(weights.sum() ** 2 / (weights @ weights))


def domain_weights(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    reweight: Literal["source", "target", "both"] = "both",
    shrinkage: float = 0.5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Convert calibrated estimates of ``P(target|x)`` into overlap weights.

    Estimate these probabilities out of sample or out of fold with a calibrated
    domain classifier; in-sample predictions on the tested observations
    invalidate the downstream test.

    Parameters
    ----------
    source : NDArray[np.float64]
        1-D array of out-of-sample or out-of-fold ``P(target|x)`` estimates for
        source observations, in ``[0, 1]``.
    target : NDArray[np.float64]
        1-D array of out-of-sample or out-of-fold ``P(target|x)`` estimates for
        target observations, in ``[0, 1]``.
    reweight : Literal["source", "target", "both"], optional
        Which group(s) to adjust toward common support (default ``"both"``).
    shrinkage : float, optional
        Shrinkage in ``[0, 1]``. For a group-specific density ratio ``r``, the
        unnormalized weight is ``1 / (shrinkage + (1 - shrinkage) / r)``. Under
        ``reweight="both"``, ``0.5`` gives symmetric common-support overlap
        weights; under ``"source"`` or ``"target"``, ``0`` gives the unshrunk
        density ratio. ``1`` gives uniform weights (default ``0.5``).

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Normalized ``(w_source, w_target)`` weights, each summing to its sample
        size.

    Notes
    -----
    Let ``p_s`` and ``p_t`` be ``P(target|x)`` estimates for source and target
    observations, and ``n_s`` and ``n_t`` their sample sizes. Probabilities are
    clipped to ``[1e-6, 1 - 1e-6]`` before computing the raw density ratios
    ``r_s = p_s / (1 - p_s) * n_s / n_t`` for source and
    ``r_t = (1 - p_t) / p_t * n_t / n_s`` for target. Unnormalized weights are
    normalized to mean one within each group. The probability estimates must be
    calibrated under the target prior ``n_t / (n_s + n_t)`` implied by these
    arrays. If the calibration used another prior, adjust the posterior odds
    before calling this function.

    Raises
    ------
    ValueError
        If ``source`` or ``target`` is not a non-empty finite 1-D array with
        values in ``[0, 1]``, ``shrinkage`` is not in ``[0, 1]``, or
        ``reweight`` is not one of ``"source"``, ``"target"``, or ``"both"``.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> w_source, _ = ss.domain_weights(np.array([0.25, 0.4]), np.array([0.6, 0.75]))
    >>> np.round(w_source, 4)
    array([0.7692, 1.2308])
    """
    if (
        reweight not in ("source", "target", "both")
        or not (0.0 <= shrinkage <= 1.0)
        or any(
            p.ndim != 1 or p.size == 0 or not np.all((p >= 0.0) & (p <= 1.0))
            for p in (source, target)
        )
    ):
        raise ValueError(
            "source and target must be non-empty 1-D arrays in [0, 1], "
            "shrinkage in [0, 1], and reweight in ('source', 'target', 'both')."
        )

    def normalize(ratio: NDArray[np.float64]) -> NDArray[np.float64]:
        weights = 1.0 / (shrinkage + (1.0 - shrinkage) / ratio)
        return weights / weights.mean()

    n_s, n_t = source.size, target.size
    if reweight == "target":
        w_source = np.ones_like(source)
    else:
        p_s = np.clip(source, 1e-6, 1.0 - 1e-6)
        w_source = normalize(p_s / (1.0 - p_s) * (n_s / n_t))
    if reweight == "source":
        w_target = np.ones_like(target)
    else:
        p_t = np.clip(target, 1e-6, 1.0 - 1e-6)
        w_target = normalize((1.0 - p_t) / p_t * (n_t / n_s))
    return w_source, w_target
