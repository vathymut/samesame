"""One score compared between candidate and reference samples."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from . import _inference
from ._rank_stats import dsos_null, rank_shift_null
from ._result import TestResult
from ._types import AlternativeStr, Seed, TestId, VectorStat
from ._validation import check_allowed, check_same_length, finite_1d
from ._weighting import OverlapWeights

type _TwoSampleNull = Callable[
    [NDArray[np.int_], NDArray[np.int_], NDArray[np.float64] | None],
    VectorStat,
]


def _check_overlap_weights(
    overlap_weights: OverlapWeights | None,
    candidate: NDArray,
    reference: NDArray,
) -> OverlapWeights | None:
    """Validate optional overlap weights against the samples."""
    if overlap_weights is None:
        return None
    if not isinstance(overlap_weights, OverlapWeights):
        raise TypeError(
            "overlap_weights must be OverlapWeights or None, "
            f"got {type(overlap_weights).__name__}"
        )
    check_same_length(
        "candidate",
        candidate,
        "overlap_weights.candidate",
        overlap_weights.candidate,
    )
    check_same_length(
        "reference",
        reference,
        "overlap_weights.reference",
        overlap_weights.reference,
    )
    return overlap_weights


def _run_two_sample(
    test_id: TestId,
    candidate: NDArray,
    reference: NDArray,
    *,
    descending: bool,
    null_factory: _TwoSampleNull,
    alternative: AlternativeStr,
    overlap_weights: OverlapWeights | None,
    seed: Seed,
    n_permutations: int,
    batch: int | None,
) -> TestResult:
    """Validate the samples and run one two-sample permutation test."""
    cand = finite_1d("candidate", candidate)
    ref = finite_1d("reference", reference)
    weights = _check_overlap_weights(overlap_weights, cand, ref)
    direction = check_allowed(test_id, alternative)
    # Keep reference scores first and candidate scores second so the
    # permutation stream stays stable. Labels: reference=0, candidate=1.
    scores = np.concatenate((ref, cand))
    labels = np.repeat([0, 1], [ref.size, cand.size])
    weight = (
        None
        if weights is None
        else np.concatenate((weights.reference, weights.candidate))
    )
    order = np.argsort(
        -scores if descending else scores,
        kind="stable",
    )
    ends = np.flatnonzero(np.diff(scores[order], append=np.inf) != 0)
    weight_sorted = weight[order] if weight is not None else None
    # One pooled sample of labels. SciPy's "pairings" permutes the
    # labels across the fixed scores, which is the independent
    # two-sample label-permutation null.
    pvalue, statistic = _inference.run_permutation(
        (labels,),
        null_factory(order, ends, weight_sorted),
        permutation_type="pairings",
        alternative=direction,
        seed=seed,
        n_permutations=n_permutations,
        batch=batch,
    )
    return TestResult(
        pvalue=pvalue,
        statistic=statistic,
        test_id=test_id,
        method="permutation",
        alternative=direction.value,
    )


def rank_shift(
    candidate: NDArray,
    reference: NDArray,
    *,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    overlap_weights: OverlapWeights | None = None,
    seed: np.random.Generator | int | np.random.SeedSequence | None = 0,
    n_permutations: int = 9999,
    batch: int | None = None,
) -> TestResult:
    """Test rank separation between two samples.

    The statistic is AUROC, with ``candidate`` labeled 1: the
    probability that a ``candidate`` value ranks above a ``reference``
    value, with ties counting as half. For unweighted samples, it equals
    the Mann–Whitney U statistic divided by the product of the two group
    sizes.

    Parameters
    ----------
    candidate :
        Scores under review with shape ``(n_candidate,)``.
    reference :
        Baseline scores with shape ``(n_reference,)``.
    alternative :
        Tested direction. ``"two-sided"`` tests any rank separation.
        ``"greater"`` tests higher candidate ranks. ``"less"`` tests
        lower candidate ranks.
    overlap_weights :
        Mean-normalized overlap weights, or ``None`` when unweighted.
        Use ``OverlapWeights.from_probs`` to build weights and check
        ``weights.ess`` before testing.
    seed :
        Random state: ``None``, ``int``, ``numpy.random.Generator``, or
        ``numpy.random.SeedSequence``. Defaults to ``0`` for a repeatable
        run. Pass ``None`` for a non-repeatable run.
    n_permutations :
        Requested maximum number of resamples.
    batch :
        Number of resamples to process in each batch. ``None``
        processes all resamples at once.

    Returns
    -------
    TestResult
        Frozen result with the p-value, the observed AUROC, the test
        identifier, the method, and the alternative.

    Notes
    -----
    ``rank_shift`` is the renamed ``mann_whitney_u`` function and the
    AUROC form of the Mann–Whitney U test, also called the Wilcoxon
    rank-sum test. It reports AUROC, not ``U``. Ties use tie-group
    masses with 0.5 weight, the same convention as average ranks
    (midranks) in other packages. No jitter is needed.

    The permutation null assumes group labels are exchangeable across
    the pooled scores, with group sizes fixed. This is stronger than a
    null that only says the probability that a ``candidate`` value ranks
    above a ``reference`` value is ``0.5``. The observed configuration
    contributes to the permutation tail count, so the p-value is never
    zero.

    This function runs permutation inference only. For asymptotic inference,
    use ``scipy.stats.mannwhitneyu(..., method="asymptotic")``, which
    reports ``U``, not AUROC.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> result = ss.rank_shift(
    ...     np.array([0.4, 0.5]),
    ...     np.array([0.1, 0.2]),
    ...     seed=np.random.default_rng(12345),
    ... )
    >>> round(result.statistic, 3)
    1.0
    >>> result.test_id
    'rank_shift'
    """
    return _run_two_sample(
        "rank_shift",
        candidate,
        reference,
        descending=False,
        null_factory=rank_shift_null,
        alternative=alternative,
        overlap_weights=overlap_weights,
        seed=seed,
        n_permutations=n_permutations,
        batch=batch,
    )


def adverse_shift(
    candidate: NDArray,
    reference: NDArray,
    *,
    overlap_weights: OverlapWeights | None = None,
    seed: np.random.Generator | int | np.random.SeedSequence | None = 0,
    n_permutations: int = 9999,
    batch: int | None = None,
) -> TestResult:
    """Test for adverse tail shift.

    The test is the D-SOS test of Kamulete (2022), also written ``dsos``.
    It is one-sided by design and always reports
    ``alternative="greater"``. Higher values must mean more harm.
    Reverse the sign when lower values mark worse outcomes.

    Parameters
    ----------
    candidate :
        Scores under review with shape ``(n_candidate,)``.
    reference :
        Baseline scores with shape ``(n_reference,)``.
    overlap_weights :
        Mean-normalized overlap weights, or ``None`` when unweighted.
        Use ``OverlapWeights.from_probs`` to build weights and check
        ``weights.ess`` before testing.
    seed :
        Random state: ``None``, ``int``, ``numpy.random.Generator``, or
        ``numpy.random.SeedSequence``. Defaults to ``0`` for a repeatable
        run. Pass ``None`` for a non-repeatable run.
    n_permutations :
        Requested maximum number of resamples.
    batch :
        Number of resamples to process in each batch. ``None``
        processes all resamples at once.

    Returns
    -------
    TestResult
        Frozen result with the p-value, the observed tail-weighted AUC,
        the test identifier, the method, and the alternative.

    Notes
    -----
    The null is that the ``candidate`` sample is not substantively worse
    than the ``reference`` sample. The test is one-sided and reports the
    ``greater`` alternative, so a lower candidate sample is not evidence
    of adverse shift. The permutation reference assumes group labels are
    exchangeable across the pooled scores, with group sizes fixed. The
    observed configuration contributes to the tail count, so the p-value
    is never zero.

    The statistic is a tail-weighted AUC, not AUROC. It integrates
    ``TPR * (1 - FPR)^2`` over the empirical ROC curve.

    The p-value is valid only when the scores reflect out-of-sample
    predictions. In-sample scores are overfitted, and mixing in-sample
    and out-of-sample scores voids the test. A fresh validation set is
    the simplest fix.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> result = ss.adverse_shift(
    ...     np.array([0.4, 0.5]),
    ...     np.array([0.1, 0.2]),
    ...     seed=np.random.default_rng(12345),
    ... )
    >>> round(result.statistic, 3)
    0.375
    >>> result.test_id
    'adverse_shift'
    """
    return _run_two_sample(
        "adverse_shift",
        candidate,
        reference,
        descending=True,
        null_factory=dsos_null,
        alternative="greater",
        overlap_weights=overlap_weights,
        seed=seed,
        n_permutations=n_permutations,
        batch=batch,
    )
