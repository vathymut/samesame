"""Two scorers compared on one labeled sample."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, rankdata

from ._inference import _Holder
from ._result import TestResult
from ._types import Alternative, Seed, VectorStat
from ._validation import check_alternative, check_same_length, frozen_labels


def _counts_le(sorted_ranks: NDArray[np.float64], thresholds: NDArray) -> NDArray:
    """Return counts of ranks at or below each threshold.

    Counts use ``<=`` on sorted midranks. This matches
    ``searchsorted(..., side="right")`` for one batch. The two-sample
    path uses tie-group masses because it supports weights. The paired
    path uses midranks because weights are always ``None`` here.
    """
    # Chunked by the caller to bound (batch, ranks, thresholds) memory.
    return (sorted_ranks[:, :, None] <= thresholds).sum(axis=1)


def _case_counts(pos: NDArray[np.bool_]) -> tuple[int, int]:
    """Return case and control counts from the case mask."""
    m = int(pos.sum())
    return m, int(pos.size) - m


def _auroc_from_ranks(
    ranks: NDArray[np.float64],
    pos: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Return AUROC from average ranks of one scorer."""
    m, n = _case_counts(pos)
    base = m * (m + 1.0) / 2.0
    return np.asarray((ranks[..., pos].sum(axis=-1) - base) / (m * n))


def _delong_diff_and_z(data: _Paired) -> tuple[float, float]:
    """Return the observed DeLong ``(difference, z-score)``.

    A non-finite or non-positive variance returns ``z=0`` when the AUROCs
    are equal, or an infinite ``z`` with the sign of ``diff``.
    """
    pos = data._labels == 1
    m, n = _case_counts(pos)
    candidate = float(_auroc_from_ranks(rankdata(data._candidate), pos))
    reference = float(_auroc_from_ranks(rankdata(data._reference), pos))
    order = np.argsort(-data._labels, kind="stable")
    stacked = np.vstack((data._candidate, data._reference))[:, order]
    tx = rankdata(stacked[:, :m], axis=-1)
    ty = rankdata(stacked[:, m:], axis=-1)
    tz = rankdata(stacked, axis=-1)
    v_pos = (tz[:, :m] - tx) / n
    v_neg = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v_pos) / m + np.cov(v_neg) / n
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    diff = candidate - reference
    if not np.isfinite(var) or var <= 0.0:
        z = 0.0 if diff == 0.0 else float(np.inf * np.sign(diff))
    else:
        z = diff / float(np.sqrt(var))
    return diff, z


type _NullFactory = Callable[[NDArray[np.bool_]], VectorStat]


class _Paired(_Holder):
    """Store labels and paired scores for a paired test."""

    __slots__ = ("_labels",)

    _test_name: ClassVar[str]
    _null_factory: ClassVar[_NullFactory]
    _permutation_type = "samples"

    def __init__(
        self,
        labels: NDArray[np.int_],
        candidate: NDArray[np.float64],
        reference: NDArray[np.float64],
    ) -> None:
        # Non-binary labels would silently corrupt the midrank covariance, so
        # the binary and both-classes guards stay; ragged input raises
        # ValueError from np.asarray naturally.
        y = frozen_labels(labels)
        super().__init__(candidate, reference)
        check_same_length("candidate", self._candidate, "labels", y)
        check_same_length("reference", self._reference, "labels", y)
        self._labels = y

    def __repr__(self) -> str:
        pos = self._labels == 1
        m, n = _case_counts(pos)
        name = type(self).__name__
        return f"{name}(n_samples={pos.size}, n_cases={m}, n_controls={n})"

    def _prepare(self) -> tuple[tuple[NDArray, ...], VectorStat]:
        """Return paired scores and the vectorized swap statistic."""
        pos = self._labels == 1
        # SciPy's "samples" is the paired null: candidate and reference
        # are swapped within each case.
        return (self._candidate, self._reference), type(self)._null_factory(pos)


def _delong_vec_stat(pos: NDArray[np.bool_]) -> VectorStat:
    """Return the vectorized paired AUROC difference."""

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        rc = rankdata(np.asarray(samples[0]), axis=-1)
        rd = rankdata(np.asarray(samples[1]), axis=-1)
        return _auroc_from_ranks(rc, pos) - _auroc_from_ranks(rd, pos)

    return vec_stat


def _venkatraman_vec_stat(pos: NDArray[np.bool_]) -> VectorStat:
    """Return the vectorized ROC-curve gap."""
    neg = ~pos
    m, n = _case_counts(pos)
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
            stop = min(total, start + chunk)
            r_fn = _counts_le(r_cases[start:stop], thresholds)
            r_fp = n - _counts_le(r_controls[start:stop], thresholds)
            s_fn = _counts_le(s_cases[start:stop], thresholds)
            s_fp = n - _counts_le(s_controls[start:stop], thresholds)
            out[start:stop] = np.abs((s_fn + s_fp) - (r_fn + r_fp)).sum(axis=1)
        return np.asarray(out[0]) if scalar else out

    return vec_stat


class DeLong(_Paired):
    """Compare how well two models rank cases with a known outcome.

    Use this paired test when overall ranking matters. It compares AUROC
    values, the probability of ranking a case with the outcome above one
    without it (ties count as half). The null hypothesis is that the two
    AUROC values are equal, so their difference is zero. The test does not
    compare the models' full trade-offs across cutoffs; use `Venkatraman`
    for that.

    The test is also called DeLong's test for two correlated ROC curves.

    Parameters
    ----------
    labels :
        Binary labels (``0``/``1``) with shape ``(n_samples,)``. Both
        classes must exist. The class copies and freezes the array.
    candidate :
        Scores under review with shape ``(n_samples,)``. The minuend uses
        ``statistic = AUROC(candidate) - AUROC(reference)``. The class copies
        and freezes the array.
    reference :
        Baseline scores with shape ``(n_samples,)``. The test subtracts
        these scores. The class copies and freezes the array.

    Notes
    -----
    Read the observed difference from ``.statistic`` before you resample.

    Run asymptotic inference with ``.asymptotic()``, for example
    ``test.asymptotic(alternative="greater")``. Run permutation inference
    with ``.permutation()``, for example
    ``test.permutation(alternative="greater", seed=42)``.

    Order is positional. ``alternative="greater"`` tests whether the
    candidate AUROC is higher than the reference AUROC;
    ``"less"`` tests whether it is lower. The asymptotic method
    tests a zero AUROC difference with a paired covariance estimate and a
    normal reference distribution.

    The two curves are correlated because both scores come from the same
    cases. The variance of their difference is not the sum of their
    variances; the covariance term accounts for how the scores move
    together. For paired scores,
    ``Var(c - r) = Var(c) + Var(r) - 2 Cov(c, r)``. The asymptotic method
    estimates that covariance from the scores' structural components and
    midranks.

    The permutation method swaps candidate and reference predictions
    within each case; its null is within-case exchangeability.

    The result reports the AUROC difference, not ``Z`` or a confidence
    interval.

    See Also
    --------
    MannWhitneyU : Two-sample permutation test of rank separation.
    Dsos : One-sided tail-weighted test in a defined harm direction.
    Venkatraman : Paired comparison of full ROC curves.

    References
    ----------
    DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988).
    Comparing the areas under two or more correlated receiver operating
    characteristic curves: A nonparametric approach. *Biometrics*,
    44(3), 837–845.

    Sun, X., and Xu, W. (2014). Fast implementation of DeLong's algorithm
    for comparing the areas under correlated receiver operating
    characteristic curves. *IEEE Signal Processing Letters*, 21(11),
    1389–1393.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> labels = np.array([0, 0, 0, 1, 1, 1])
    >>> candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    >>> reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])
    >>> test = ss.DeLong(labels, candidate, reference)
    >>> result = test.asymptotic(alternative="greater")
    >>> result.test_name
    'DeLong (asymptotic)'
    >>> round(float(result.statistic), 3)
    0.222
    >>> round(float(result.pvalue), 3)
    0.143
    >>> perm = ss.DeLong(labels, candidate, reference)
    >>> presult = perm.permutation(seed=42, n_permutations=64, alternative="greater")
    >>> presult.test_name
    'DeLong (permutation)'
    >>> round(float(presult.statistic), 3)
    0.222
    >>> round(float(presult.pvalue), 3)
    0.062
    >>> presult.alternative
    'greater'
    """

    __slots__ = ()
    _test_name = "DeLong (permutation)"
    _null_factory = _delong_vec_stat

    def asymptotic(self, *, alternative: str = "two-sided") -> TestResult:
        """Run DeLong with asymptotic inference.

        Parameters
        ----------
        alternative :
            Tested direction. ``"two-sided"`` tests any difference.
            ``"greater"`` tests higher candidate AUROC. ``"less"`` tests
            lower candidate AUROC.

        Returns
        -------
        TestResult
            Frozen result. ``statistic`` is the AUROC difference.

        Notes
        -----
        If the variance is zero, the normal approximation is undefined.
        With the default two-sided alternative, the result reports
        ``p = 1.0`` when the AUROCs are equal and ``p = 0.0`` when they
        differ. A one-sided alternative reports ``p = 0.5`` when they are
        equal. Do not read this as strong evidence.
        """
        direction = check_alternative(alternative)
        diff, z = _delong_diff_and_z(self)
        if direction == Alternative.TWO_SIDED:
            pvalue = float(2.0 * norm.sf(abs(z)))
        elif direction == Alternative.GREATER:
            pvalue = float(norm.sf(z))
        else:
            pvalue = float(norm.cdf(z))
        return TestResult(
            pvalue=pvalue,
            statistic=diff,
            test_name="DeLong (asymptotic)",
            alternative=direction,
        )

    def permutation(
        self,
        *,
        alternative: str = "two-sided",
        seed: Seed = 0,
        n_permutations: int = 9999,
        batch: int | None = None,
    ) -> TestResult:
        """Run DeLong with paired permutation inference.

        Parameters
        ----------
        alternative :
            Tested direction. ``"two-sided"`` tests any difference.
            ``"greater"`` tests higher candidate AUROC. ``"less"`` tests
            lower candidate AUROC.
        seed :
            Random state: ``None``, ``int``, ``numpy.random.Generator``, or
            ``numpy.random.SeedSequence``. Defaults to ``0`` for a repeatable
            run. Pass ``None`` for a non-repeatable run. A supplied
            ``Generator`` advances when used.
        n_permutations :
            Requested maximum number of resamples. If fewer arrangements
            are available, SciPy evaluates them all.
        batch :
            Number of resamples to process in each batch. ``None``
            processes all resamples at once.

        Returns
        -------
        TestResult
            Frozen result. ``statistic`` is the AUROC difference.

        Notes
        -----
        The permutation null swaps candidate and reference predictions
        within each case. It assumes the two scores are exchangeable
        within each case.
        """
        return self._run(
            check_alternative(alternative),
            seed=seed,
            n_permutations=n_permutations,
            batch=batch,
        )


class Venkatraman(_Paired):
    """Check whether two models have different ROC curves.

    Use this test to compare the models' trade-offs across cutoffs on the
    same cases with known outcomes. The null hypothesis is that the two
    curves are identical at every operating point, that is, they are
    perfectly superposed. It does not say which model is better.

    The test is also called the Venkatraman-Begg test for a paired
    design.

    Parameters
    ----------
    labels :
        Binary labels (``0``/``1``) with shape ``(n_samples,)``. Both
        classes must exist. The class copies and freezes the array.
    candidate :
        Scores under review with shape ``(n_samples,)``. The class copies
        and freezes the array.
    reference :
        Baseline scores with shape ``(n_samples,)``. The class copies
        and freezes the array.

    Notes
    -----
    Read the observed curve gap from ``.statistic`` before you resample.

    Run with ``.permutation()``, for example ``test.permutation(seed=42)``.
    This test uses permutation inference and swaps candidate and reference
    within each observation. It reports ``alternative="greater"`` because
    the gap is non-negative and larger gaps count as more extreme. No
    reference implementation documents an asymptotic mode, so this package
    does not provide one.

    The test compares paired empirical ROC curves, not only their AUROC
    values. Equal AUROC values do not mean identical curves. The statistic
    is the summed absolute gap between the curves at rank thresholds. At
    each threshold, the gap compares the total number of errors each
    scorer makes: cases ranked at or below the threshold plus controls
    ranked above it. The statistic is non-negative and symmetric, and
    equals ``0.0`` for identical scorers. The permutation null swaps
    candidate and reference within each observation. A small p-value is
    evidence against within-case exchangeability; it does not mean one
    model has higher AUROC. Compare AUROC values with `DeLong`.

    See Also
    --------
    DeLong : Paired comparison of AUROC values.
    Dsos : One-sided tail-weighted test in a defined harm direction.

    References
    ----------
    Venkatraman, E. S., and Begg, C. B. (1996). A distribution-free
    procedure for comparing receiver operating characteristic curves from
    a paired experiment. *Biometrika*, 83(4), 835–848.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> labels = np.array([0, 0, 0, 1, 1, 1])
    >>> candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    >>> reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])
    >>> test = ss.Venkatraman(labels, candidate, reference)
    >>> result = test.permutation(seed=42, n_permutations=32)
    >>> result.test_name
    'Venkatraman (permutation)'
    >>> round(float(result.statistic), 3)
    4.0
    >>> round(float(result.pvalue), 3)
    0.333
    """

    __slots__ = ()
    _test_name = "Venkatraman (permutation)"
    _alternative = Alternative.GREATER
    _null_factory = _venkatraman_vec_stat
