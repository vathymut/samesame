"""One score compared between candidate and reference samples."""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid

from ._inference import _Holder
from ._types import Alternative, VectorStat
from ._validation import check_same_length
from ._weighting import Overlap


def _grouped_masses(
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


def _leading_zero_cumsum(values: NDArray) -> NDArray:
    """Return a cumulative sum with a leading zero column."""
    zero = np.zeros((*values.shape[:-1], 1), dtype=values.dtype)
    return np.concatenate((zero, np.cumsum(values, axis=-1)), axis=-1)


type _NullFactory = Callable[
    [NDArray[np.int_], NDArray[np.int_], NDArray[np.float64] | None],
    VectorStat,
]


class _TwoSample(_Holder):
    """Store scores and optional weights for a two-sample test."""

    __slots__ = ("_overlap_weights",)

    _test_name: ClassVar[str]
    _descending: ClassVar[bool]
    _null_factory: ClassVar[_NullFactory]
    _permutation_type = "pairings"

    def __init__(
        self,
        candidate: NDArray[np.float64],
        reference: NDArray[np.float64],
        *,
        overlap_weights: Overlap | None = None,
    ) -> None:
        super().__init__(candidate, reference)
        if overlap_weights is None:
            self._overlap_weights = None
            return
        if not isinstance(overlap_weights, Overlap):
            raise TypeError(
                "overlap_weights must be Overlap or None, "
                f"got {type(overlap_weights).__name__}"
            )
        check_same_length(
            "candidate",
            self._candidate,
            "overlap_weights.candidate",
            overlap_weights.candidate,
        )
        check_same_length(
            "reference",
            self._reference,
            "overlap_weights.reference",
            overlap_weights.reference,
        )
        self._overlap_weights = overlap_weights

    def __repr__(self) -> str:
        name = type(self).__name__
        return (
            f"{name}(n_candidate={self._candidate.size}, "
            f"n_reference={self._reference.size}, "
            f"weighted={self._overlap_weights is not None})"
        )

    def _prepare(self) -> tuple[tuple[NDArray, ...], VectorStat]:
        """Return pooled labels and the vectorized null statistic."""
        # Keep reference scores first and candidate scores second so the
        # permutation stream stays stable. Labels: reference=0, candidate=1.
        scores = np.concatenate((self._reference, self._candidate))
        labels = np.repeat([0, 1], [self._reference.size, self._candidate.size])
        weight = (
            None
            if self._overlap_weights is None
            else np.concatenate(
                (self._overlap_weights.reference, self._overlap_weights.candidate)
            )
        )
        order = np.argsort(
            -scores if self._descending else scores,
            kind="stable",
        )
        ends = np.flatnonzero(np.diff(scores[order], append=np.inf) != 0)
        weight_sorted = weight[order] if weight is not None else None
        # One pooled sample of labels. SciPy's "pairings" permutes the
        # labels across the fixed scores, which is the independent
        # two-sample label-permutation null.
        return (labels,), type(self)._null_factory(order, ends, weight_sorted)


def _mann_whitney_null(
    order: NDArray[np.int_],
    ends: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> VectorStat:
    """Return the vectorized AUROC null for ``permutation_test``."""

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        positive, negative, positive_total, negative_total = _grouped_masses(
            samples[0], order, weight_sorted, ends
        )
        cum_q = _leading_zero_cumsum(negative[..., :-1])
        num = (positive * (cum_q + 0.5 * negative)).sum(axis=-1)
        den = positive_total * negative_total
        return np.asarray(num / den)

    return vec_stat


def _dsos_null(
    order: NDArray[np.int_],
    ends: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> VectorStat:
    """Return the vectorized tail-AUC null for ``permutation_test``."""

    def vec_stat(*samples: NDArray, axis: int = -1) -> NDArray[np.float64]:
        positive, negative, positive_total, negative_total = _grouped_masses(
            samples[0], order, weight_sorted, ends
        )
        tot_p = positive_total[..., None]
        tot_q = negative_total[..., None]
        tpr = _leading_zero_cumsum(positive) / tot_p
        fpr = _leading_zero_cumsum(negative) / tot_q
        return np.asarray(trapezoid(tpr * (1.0 - fpr) ** 2, fpr, axis=-1))

    return vec_stat


class MannWhitneyU(_TwoSample):
    """Test for rank separation between two groups.

    The statistic is the probabilistic index: the probability that a
    ``candidate`` value exceeds a ``reference`` value, with ties counting
    as half. It is also the empirical AUROC when ``candidate`` is labeled
    ``1``. The two-sided test compares this statistic with the distribution
    from permuting group labels. The statistic describes rank separation;
    it does not test every possible distributional difference or say
    whether anyone is worse off.

    The test is also called the Wilcoxon rank-sum test or the
    Mann-Whitney-Wilcoxon test. The probabilistic index is also called
    the probability of superiority or the common-language effect size.

    Parameters
    ----------
    candidate :
        Scores under review with shape ``(n_candidate,)``.
    reference :
        Baseline scores with shape ``(n_reference,)``.
    overlap_weights :
        Mean-normalized overlap weights, or ``None`` when unweighted.
        Use ``Overlap.from_probs`` to build weights and check
        ``weights.ess`` before testing.

    Notes
    -----
    Read the observed AUROC from ``.statistic`` before you resample.

    Run with ``.permutation()``, for example ``test.permutation(seed=42)``.
    It uses permutation inference only. The only supported alternative is
    ``"two-sided"``. The package does not implement asymptotic inference;
    use ``scipy.stats.mannwhitneyu(..., method="asymptotic")`` for that null.

    The permutation null assumes group labels are exchangeable across the
    pooled scores, with group sizes fixed. This is stronger than a null
    that only says the probabilistic index equals ``0.5``. Scores and
    supplied weights remain fixed during permutations. A p-value from this
    test does not apply to the weaker probability null when the group
    distributions differ.

    Weighting uses overlap weights. Pass ``overlap_weights`` to the constructor.
    Check ``weights.ess`` before interpreting a weighted p-value.

    See Also
    --------
    Dsos : One-sided tail-weighted test in a defined harm direction.
    DeLong : Paired comparison of two models' AUROCs.

    References
    ----------
    Mann, H. B., and Whitney, D. R. (1947). On a test of whether one of
    two random variables is stochastically larger than the other.
    *Annals of Mathematical Statistics*, 18(1), 50–60.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> test = ss.MannWhitneyU(np.array([0.4, 0.5]), np.array([0.1, 0.2]))
    >>> round(test.statistic, 3)
    1.0
    >>> result = test.permutation(seed=np.random.default_rng(12345))
    >>> result.test_name
    'Mann-Whitney U (permutation)'
    >>> result.alternative
    'two-sided'
    """

    __slots__ = ()
    _test_name = "Mann-Whitney U (permutation)"
    _alternative = Alternative.TWO_SIDED
    _descending = False
    _null_factory = _mann_whitney_null


class Dsos(_TwoSample):
    """Test for movement into a high-value range linked to harm.

    Higher values must mean more harm. Reverse the sign when lower values
    mark worse outcomes. The one-sided ``greater`` alternative tests for
    a larger tail-weighted AUC.

    D-SOS asks whether the ``candidate`` sample is worse off than the
    ``reference`` sample. It does not ask whether the two samples are
    equal. A test of equal distributions can reject for a harmless change;
    this test is one-sided by design, so a cleaner ``candidate`` sample
    does not raise an alarm.

    Parameters
    ----------
    candidate :
        Scores under review with shape ``(n_candidate,)``.
    reference :
        Baseline scores with shape ``(n_reference,)``.
    overlap_weights :
        Mean-normalized overlap weights, or ``None`` when unweighted.
        Use ``Overlap.from_probs`` to build weights and check
        ``weights.ess`` before testing.

    Notes
    -----
    Read the observed tail-weighted AUC from ``.statistic`` before you
    resample.

    Run permutation inference with ``.permutation()``, for example
    ``test.permutation(seed=42)``. The only supported alternative is
    ``"greater"``.

    The statistic integrates ``TPR * (1 - FPR)^2`` over the empirical
    ROC curve. It is between ``0`` and ``1`` and is not AUROC. It labels
    ``candidate`` as ``1`` and ``reference`` as ``0``. It gives more
    weight to separation at high scores. The D-SOS paper calls its related
    statistic the weighted AUC (WAUC).

    The permutation distribution permutes labels while keeping scores and
    weights fixed. Its null assumes group labels are exchangeable across
    the pooled scores, with group sizes fixed. A small p-value is evidence
    against that null, not proof of real-world harm.

    The p-value is valid only when the scores reflect out-of-sample
    behaviour. In-sample scores are overfitted.

    Weighting uses overlap weights. Pass ``overlap_weights`` to the constructor.
    Check ``weights.ess`` before interpreting a weighted p-value.

    See Also
    --------
    MannWhitneyU : Two-sided permutation test of rank separation.
    DeLong : Paired comparison of two models' AUROCs.

    References
    ----------
    Kamulete, V. M. (2022). Test for non-negligible adverse shifts.
    *Proceedings of the 38th Conference on Uncertainty in Artificial
    Intelligence*, PMLR 180, 959–968.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> test = ss.Dsos(np.array([0.4, 0.5]), np.array([0.1, 0.2]))
    >>> round(test.statistic, 3)
    0.375
    >>> result = test.permutation(seed=np.random.default_rng(12345))
    >>> result.test_name
    'D-SOS (permutation)'
    >>> result.alternative
    'greater'
    """

    __slots__ = ()
    _test_name = "D-SOS (permutation)"
    _alternative = Alternative.GREATER
    _descending = True
    _null_factory = _dsos_null
