"""Two scorers compared on one labeled sample."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from . import _inference
from ._paired_stats import delong_diff_and_z, delong_vec_stat, venkatraman_vec_stat
from ._result import TestResult
from ._types import Alternative, Seed, TestId, VectorStat
from ._validation import (
    check_allowed,
    check_paired_method,
    check_same_length,
    finite_1d,
    validated_labels,
)

type _PairedNull = Callable[[NDArray[np.bool_]], VectorStat]


def _validate_paired(
    labels: NDArray,
    candidate: NDArray,
    reference: NDArray,
) -> tuple[NDArray[np.int_], NDArray[np.float64], NDArray[np.float64]]:
    """Validate paired inputs and return ``(labels, candidate, reference)``."""
    y = validated_labels(labels)
    cand = finite_1d("candidate", candidate)
    ref = finite_1d("reference", reference)
    check_same_length("candidate", cand, "labels", y)
    check_same_length("reference", ref, "labels", y)
    return y, cand, ref


def _run_paired(
    test_id: TestId,
    pos: NDArray[np.bool_],
    cand: NDArray[np.float64],
    ref: NDArray[np.float64],
    *,
    null_factory: _PairedNull,
    alternative: Alternative,
    seed: Seed,
    n_permutations: int,
    batch: int | None,
) -> TestResult:
    """Run one paired permutation test on validated inputs."""
    # SciPy's "samples" is the paired null: candidate and reference
    # are swapped within each case.
    pvalue, statistic = _inference.run_permutation(
        (cand, ref),
        null_factory(pos),
        permutation_type="samples",
        alternative=alternative,
        seed=seed,
        n_permutations=n_permutations,
        batch=batch,
    )
    return TestResult(
        pvalue=pvalue,
        statistic=statistic,
        test_id=test_id,
        method="permutation",
        alternative=alternative.value,
    )


def auroc_difference(
    labels: NDArray,
    candidate: NDArray,
    reference: NDArray,
    *,
    method: Literal["asymptotic", "permutation"] = "asymptotic",
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    seed: np.random.Generator | int | np.random.SeedSequence | None = 0,
    n_permutations: int = 9999,
    batch: int | None = None,
) -> TestResult:
    """Compare the AUROC of two scorers on shared cases.

    The statistic is ``AUROC(candidate) - AUROC(reference)``. The default
    asymptotic method is DeLong's test for two correlated ROC curves.

    Parameters
    ----------
    labels :
        Binary labels (``0``/``1``) with shape ``(n_samples,)``. Both
        classes must exist.
    candidate :
        Scores under review with shape ``(n_samples,)``.
    reference :
        Baseline scores with shape ``(n_samples,)``.
    method :
        ``"asymptotic"`` uses DeLong's normal approximation and ignores
        ``seed``, ``n_permutations``, and ``batch``. ``"permutation"``
        swaps candidate and reference scores within each case.
    alternative :
        Tested direction. ``"two-sided"`` tests any difference.
        ``"greater"`` tests higher candidate AUROC. ``"less"`` tests
        lower candidate AUROC.
    seed :
        Random state for ``method="permutation"``. Defaults to ``0``.
    n_permutations :
        Maximum number of resamples for ``method="permutation"``.
    batch :
        Resamples per batch for ``method="permutation"``. ``None``
        processes all at once.

    Returns
    -------
    TestResult
        Frozen result with the p-value, observed AUROC difference, test
        identifier, method, and alternative.

    Notes
    -----
    With the asymptotic method, the null is that the two AUROC values are
    equal. With permutation, the null assumes the two scores are
    exchangeable within each case. Both methods account for the pairing
    because they use the same cases.

    The asymptotic approximation is undefined when the variance of the
    difference is zero, for example when both AUROCs are 1. It then
    reports a boundary p-value: with ``alternative="two-sided"``, ``1.0``
    for equal AUROCs and ``0.0`` for unequal AUROCs. With a one-sided
    alternative, it reports ``0.5`` for equal AUROCs and ``0.0`` or
    ``1.0`` for an unequal difference. Do not read boundary values as
    strong evidence. Permutation p-values are never zero.

    Use the asymptotic method for routine comparisons. Consider
    ``method="permutation"`` for small samples or AUROCs near 0 or 1. Use
    ``roc_curve_difference`` when the question is curve shape across
    cutoffs.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> labels = np.array([0, 0, 0, 1, 1, 1])
    >>> candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    >>> reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])
    >>> result = ss.auroc_difference(
    ...     labels=labels,
    ...     candidate=candidate,
    ...     reference=reference,
    ...     alternative="greater",
    ... )
    >>> round(float(result.statistic), 3)
    0.222
    >>> round(float(result.pvalue), 3)
    0.143
    """
    y, cand, ref = _validate_paired(labels, candidate, reference)
    checked_method = check_paired_method(method)
    direction = check_allowed("auroc_difference", alternative)
    if checked_method == "asymptotic":
        diff, z = delong_diff_and_z(y, cand, ref)
        if direction == Alternative.TWO_SIDED:
            pvalue = float(2.0 * norm.sf(abs(z)))
        elif direction == Alternative.GREATER:
            pvalue = float(norm.sf(z))
        else:
            pvalue = float(norm.cdf(z))
        return TestResult(
            pvalue=pvalue,
            statistic=diff,
            test_id="auroc_difference",
            method="asymptotic",
            alternative=direction.value,
        )
    return _run_paired(
        "auroc_difference",
        y == 1,
        cand,
        ref,
        null_factory=delong_vec_stat,
        alternative=direction,
        seed=seed,
        n_permutations=n_permutations,
        batch=batch,
    )


def roc_curve_difference(
    labels: NDArray,
    candidate: NDArray,
    reference: NDArray,
    *,
    seed: np.random.Generator | int | np.random.SeedSequence | None = 0,
    n_permutations: int = 9999,
    batch: int | None = None,
) -> TestResult:
    """Compare two ROC curves on shared labels with the Venkatraman-Begg test.

    The test is one-sided by design and always reports
    ``alternative="greater"``.

    Parameters
    ----------
    labels :
        Binary labels (``0``/``1``) with shape ``(n_samples,)``. Both
        classes must exist.
    candidate :
        Scores under review with shape ``(n_samples,)``.
    reference :
        Baseline scores with shape ``(n_samples,)``.
    seed :
        Random state: ``None``, ``int``, or NumPy ``Generator`` or
        ``SeedSequence``. Defaults to ``0`` for a repeatable run; pass
        ``None`` for a non-repeatable run.
    n_permutations :
        Maximum number of resamples.
    batch :
        Resamples per batch. ``None`` processes all at once.

    Returns
    -------
    TestResult
        Frozen result with the p-value, observed curve gap, test
        identifier, method, and alternative.

    Notes
    -----
    The null is that the two ROC curves are identical at every operating
    point. The permutation reference swaps candidate and reference scores
    within each case and assumes they are exchangeable within each case.
    The observed configuration contributes to the tail count, so the
    p-value is never zero.

    The statistic is the sum of absolute gaps in total errors across rank
    thresholds. It is not an integral, and it is zero for identical
    curves. Ties use average midranks without jitter.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> result = ss.roc_curve_difference(
    ...     labels=np.array([0, 0, 0, 1, 1, 1]),
    ...     candidate=np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
    ...     reference=np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7]),
    ...     seed=42,
    ...     n_permutations=32,
    ... )
    >>> round(float(result.statistic), 3)
    4.0
    >>> result.test_id
    'roc_curve_difference'
    """
    y, cand, ref = _validate_paired(labels, candidate, reference)
    return _run_paired(
        "roc_curve_difference",
        y == 1,
        cand,
        ref,
        null_factory=venkatraman_vec_stat,
        alternative=Alternative.GREATER,
        seed=seed,
        n_permutations=n_permutations,
        batch=batch,
    )
