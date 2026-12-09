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
from ._weighting import Weights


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

    __slots__ = ("_weights",)

    _test_name: ClassVar[str]
    _descending: ClassVar[bool]
    _null_factory: ClassVar[_NullFactory]
    _permutation_type = "pairings"

    def __init__(
        self,
        candidate: NDArray[np.float64],
        reference: NDArray[np.float64],
        *,
        weights: Weights | None = None,
    ) -> None:
        super().__init__(candidate, reference)
        if weights is None:
            self._weights = None
            return
        if not isinstance(weights, Weights):
            raise TypeError(
                f"weights must be Weights or None, got {type(weights).__name__}"
            )
        check_same_length(
            "candidate", self._candidate, "weights.candidate", weights.candidate
        )
        check_same_length(
            "reference", self._reference, "weights.reference", weights.reference
        )
        self._weights = weights

    def __repr__(self) -> str:
        name = type(self).__name__
        return (
            f"{name}(n_candidate={self._candidate.size}, "
            f"n_reference={self._reference.size}, "
            f"weighted={self._weights is not None})"
        )

    def _prepare(self) -> tuple[tuple[NDArray, ...], VectorStat]:
        """Return pooled labels and the vectorized null statistic."""
        # Keep reference scores first and candidate scores second so the
        # permutation stream stays stable. Labels: reference=0, candidate=1.
        scores = np.concatenate((self._reference, self._candidate))
        labels = np.repeat([0, 1], [self._reference.size, self._candidate.size])
        weight = (
            None
            if self._weights is None
            else np.concatenate((self._weights.reference, self._weights.candidate))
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

    Its statistic is the probabilistic index: the probability that a
    ``candidate`` value exceeds a ``reference`` value, with ties counting
    as half. The two-sided test compares this statistic with the
    distribution from permuting group labels. The statistic describes rank
    separation; it does not test every possible distributional difference
    or say whether anyone is worse off.

    The test is also called the Wilcoxon rank-sum test or the
    Mann-Whitney-Wilcoxon test. The probabilistic index is also called
    the probability of superiority or the common-language effect size.

    Parameters
    ----------
    candidate :
        Scores under review with shape ``(n_candidate,)``.
    reference :
        Baseline scores with shape ``(n_reference,)``.
    weights :
        Mean-normalized overlap weights, or ``None`` when unweighted.
        Use :meth:`Weights.from_probabilities` to build weights and check
        ``weights.ess`` before testing.

    Notes
    -----
    Run with :meth:`permutation`, for example ``test.permutation(seed=42)``.
    It uses permutation inference.
    The only supported alternative is ``"two-sided"``. The package does
    not implement asymptotic inference; use
    ``scipy.stats.mannwhitneyu(..., method="asymptotic")`` for that null.

    The test labels ``candidate`` as ``1`` and ``reference`` as ``0``.
    Its statistic is empirical AUROC, equivalent to the Mann-Whitney rank
    statistic scaled to ``[0, 1]``. The permutation null assumes group
    labels are exchangeable across the pooled scores, with group sizes
    fixed. Scores and supplied weights remain fixed during permutations.
    The p-value tests this label-exchangeability null; it does not test
    only whether the probabilistic index equals ``0.5`` when the group
    distributions otherwise differ.

    Weighting uses overlap weights. Pass ``weights`` to the constructor.
    Check ``weights.ess`` before interpreting a weighted p-value.

    See Also
    --------
    Dsos : One-sided tail-weighted test in a defined harm direction.
    DeLong : Paired comparison of two models' AUROCs.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> test = ss.MannWhitneyU(np.array([0.4, 0.5]), np.array([0.1, 0.2]))
    >>> result = test.permutation(seed=np.random.default_rng(12345))
    >>> result.test_name
    'Mann-Whitney U (permutation)'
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
    weights :
        Mean-normalized overlap weights, or ``None`` when unweighted.
        Use :meth:`Weights.from_probabilities` to build weights and check
        ``weights.ess`` before testing.

    Notes
    -----
    Run permutation inference with :meth:`permutation`, for example
    ``test.permutation(seed=42)``. The only supported alternative is
    ``"greater"``.

    The statistic integrates ``TPR * (1 - FPR)^2`` over the empirical
    ROC curve. It labels ``candidate`` as ``1`` and ``reference`` as
    ``0``. It gives more weight to separation at high scores. The D-SOS
    paper calls its related statistic the weighted AUC (WAUC).

    The permutation distribution permutes labels while keeping scores and
    weights fixed. Its null assumes group labels are exchangeable across
    the pooled scores, with group sizes fixed. A small p-value is evidence
    against that null, not proof of real-world harm.

    Weighting uses overlap weights. Pass ``weights`` to the constructor.
    Check ``weights.ess`` before interpreting a weighted p-value.

    See Also
    --------
    MannWhitneyU : Two-sided permutation test of rank separation.
    DeLong : Paired comparison of two models' AUROCs.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> test = ss.Dsos(np.array([0.4, 0.5]), np.array([0.1, 0.2]))
    >>> result = test.permutation(seed=np.random.default_rng(12345))
    >>> result.test_name
    'D-SOS (permutation)'
    """

    __slots__ = ()
    _test_name = "D-SOS (permutation)"
    _alternative = Alternative.GREATER
    _descending = True
    _null_factory = _dsos_null
