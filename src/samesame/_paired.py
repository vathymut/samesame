"""Two scorers compared on one labeled sample."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, permutation_test, rankdata

from ._common import (
    TestResult,
    _apply_permutation_settings,
    _as_readonly,
    _as_score_vector,
    _check_inference,
    _Seed,
)

__all__ = ["DeLong", "Venkatraman"]


def _average_ranks(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return average 1-based midranks."""
    order = np.argsort(x, kind="stable")
    _, inverse, counts = np.unique(x[order], return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts
    out = np.empty(x.size, dtype=float)
    out[order] = starts[inverse] + (counts[inverse] - 1.0) / 2.0 + 1.0
    return out


def _auroc_from_ranks(
    pos: NDArray[np.bool_], scores: NDArray[np.float64], m: int, n: int
) -> float:
    """Return AUROC from midranks."""
    ranks = _average_ranks(scores)
    return float((ranks[pos].sum() - m * (m + 1.0) / 2.0) / m / n)


def _roc_curve_gap(
    pos: NDArray[np.bool_],
    candidate: NDArray[np.float64],
    reference: NDArray[np.float64],
) -> float:
    """Return the summed absolute operating-point gap.

    The function ranks both scorers with :func:`_average_ranks`. It sums the
    absolute count gap over rank thresholds ``1..n``. Ties use average
    ranks and need no jitter. The value is symmetric and non-negative.
    It equals ``0.0`` for identical scorers.
    """
    n = pos.size
    thresholds = np.arange(1, n + 1)
    r = _average_ranks(np.asarray(candidate, dtype=float))
    s = _average_ranks(np.asarray(reference, dtype=float))
    r_cases = np.sort(r[pos])
    r_controls = np.sort(r[~pos])
    s_cases = np.sort(s[pos])
    s_controls = np.sort(s[~pos])
    return _summed_gap(r_cases, r_controls, s_cases, s_controls, thresholds)


def _summed_gap(
    r_cases: NDArray[np.float64],
    r_controls: NDArray[np.float64],
    s_cases: NDArray[np.float64],
    s_controls: NDArray[np.float64],
    thresholds: NDArray[np.int_],
) -> float:
    """Return the summed absolute gap for sorted rank groups."""
    r_fn = np.searchsorted(r_cases, thresholds, side="right")
    r_fp = r_controls.size - np.searchsorted(r_controls, thresholds, side="right")
    s_fn = np.searchsorted(s_cases, thresholds, side="right")
    s_fp = s_controls.size - np.searchsorted(s_controls, thresholds, side="right")
    return float(np.abs((s_fn + s_fp) - (r_fn + r_fp)).sum())


def _require_binary_labels(y_true: NDArray) -> NDArray[np.int_]:
    """Validate binary 1-D two-class labels and return a frozen copy."""
    labels = np.asarray(y_true)
    if labels.ndim != 1:
        raise ValueError(f"y_true must be 1-D, got {labels.ndim}-D")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if (labels == 1).sum() == 0 or (labels == 0).sum() == 0:
        raise ValueError("y_true must contain both classes")
    return _as_readonly(labels.astype(np.int_))


def _delong_moments(
    y_true: NDArray[np.int_],
    candidate: NDArray[np.float64],
    reference: NDArray[np.float64],
) -> tuple[float, float, float, float, float]:
    """Return DeLong normal-theory moments.

    Returns ``(diff, se, z, auc_candidate, auc_reference)``. A zero
    variance comparison returns ``se=0`` and an infinite ``z`` with the
    sign of ``diff``.
    """
    m = int((y_true == 1).sum())
    n = y_true.size - m
    stacked = np.vstack((candidate, reference))[:, np.argsort(-y_true, kind="stable")]
    tx = np.array([_average_ranks(row) for row in stacked[:, :m]])
    ty = np.array([_average_ranks(row) for row in stacked[:, m:]])
    tz = np.array([_average_ranks(row) for row in stacked])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v_pos = (tz[:, :m] - tx) / n
    v_neg = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v_pos) / m + np.cov(v_neg) / n
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if not np.isfinite(var) or var <= 0.0:
        se = 0.0
        z = 0.0 if diff == 0.0 else float(np.inf * np.sign(diff))
    else:
        se = float(np.sqrt(var))
        z = diff / se
    return diff, se, z, float(aucs[0]), float(aucs[1])


class _PairedScorersBase:
    """Shared storage for paired scorer holders."""

    def __init__(
        self,
        y_true: NDArray[np.int_],
        candidate: NDArray[np.float64],
        reference: NDArray[np.float64],
        inference: Literal["permutation", "asymptotic"],
    ) -> None:
        # Non-binary labels would silently corrupt the midrank covariance, so
        # the binary and both-classes guards stay; ragged input raises
        # ValueError from np.asarray naturally.
        _check_inference(inference)
        y = _require_binary_labels(y_true)
        cand = _as_readonly(_as_score_vector("candidate", candidate))
        if cand.size != y.size:
            raise ValueError(
                f"y_true has length {y.size}, candidate has length {cand.size}"
            )
        ref = _as_readonly(_as_score_vector("reference", reference))
        if ref.size != y.size:
            raise ValueError(
                f"y_true has length {y.size}, reference has length {ref.size}"
            )
        self._y_true: NDArray[np.int_] = y
        self._candidate: NDArray[np.float64] = cand
        self._reference: NDArray[np.float64] = ref
        self._inference: Literal["permutation", "asymptotic"] = inference
        self._seed: _Seed = None
        self._n_permutations: int = 9999
        self._batch: int | None = None

    @property
    def y_true(self) -> NDArray[np.int_]:
        """Return binary labels.

        Returns
        -------
        NDArray[np.int_]
            Read-only array with shape ``(n_samples,)``.
        """
        return self._y_true

    @property
    def candidate(self) -> NDArray[np.float64]:
        """Return candidate scores.

        Returns
        -------
        NDArray[np.float64]
            Read-only array with shape ``(n_samples,)``.
        """
        return self._candidate

    @property
    def reference(self) -> NDArray[np.float64]:
        """Return reference scores.

        Returns
        -------
        NDArray[np.float64]
            Read-only array with shape ``(n_samples,)``.
        """
        return self._reference

    @property
    def inference(self) -> Literal["permutation", "asymptotic"]:
        """Return the inference mode from construction."""
        return self._inference

    def set_permutation(
        self, seed: _Seed = None, n_permutations: int = 9999, batch: int | None = None
    ) -> Self:
        """Return a new holder configured for a paired permutation test.

        Parameters
        ----------
        seed :
            Random state used to swap model predictions: ``None``, ``int``,
            ``numpy.random.Generator``, or ``numpy.random.SeedSequence``.
        n_permutations :
            Requested maximum number of within-observation swaps. If fewer
            arrangements are available, SciPy evaluates them all.
        batch :
            Number of swaps to process in each batch. ``None`` processes
            all resamples at once. The value passes to
            ``scipy.stats.permutation_test`` unchanged.

        Returns
        -------
        Self
            A new holder of the same class. It keeps the same data. It
            uses ``inference="permutation"`` and the given policy.

        Raises
        ------
        ValueError
            If ``inference`` is ``"asymptotic"``. If ``n_permutations``
            is less than 1. Configure permutation only on
            ``inference="permutation"`` holders. Asymptotic holders take
            no `seed`.
        """
        obj = type(self)(
            self._y_true, self._candidate, self._reference, self._inference
        )
        _apply_permutation_settings(obj, self._inference, seed, n_permutations, batch)
        return obj

    def _paired_aurocs(self) -> tuple[int, int, float, float, NDArray[np.bool_]]:
        """Return ``(m, n, auc_cand, auc_ref, pos)`` for the swap null."""
        pos = self._y_true == 1
        m = int(pos.sum())
        n = self._y_true.size - m
        auc_c = _auroc_from_ranks(pos, self._candidate, m, n)
        auc_r = _auroc_from_ranks(pos, self._reference, m, n)
        return m, n, auc_c, auc_r, pos

    def _run_swap_permutations(
        self,
        vec_stat: Callable[..., NDArray[np.float64]],
        scipy_alternative: Literal["two-sided", "greater", "less"],
        test_name: Literal["DeLong (permutation)", "Venkatraman (permutation)"],
        reported_alternative: Literal["two-sided", "greater", "less"],
        auc_c: float,
        auc_r: float,
    ) -> TestResult:
        """Run the paired swap null and assemble the result."""
        res = permutation_test(
            (self._candidate, self._reference),
            vec_stat,
            permutation_type="samples",
            n_resamples=self._n_permutations,
            alternative=scipy_alternative,
            rng=self._seed,
            vectorized=True,
            batch=self._batch,
        )
        return TestResult(
            pvalue=float(res.pvalue),
            statistic=float(res.statistic),
            test_name=test_name,
            alternative=reported_alternative,
            extra={
                "null": _as_readonly(np.asarray(res.null_distribution, dtype=float)),
                "n_permutations": self._n_permutations,
                "auroc": {"candidate": auc_c, "reference": auc_r},
            },
        )


class DeLong(_PairedScorersBase):
    """Compare how well two models rank cases with a known outcome.

    Use this paired test when overall ranking matters. It compares AUROC
    values, the probability of ranking a case with the outcome above one
    without it (ties count as half). It does not compare the models' full
    trade-offs across cutoffs.

    Parameters
    ----------
    y_true :
        Binary labels (``0``/``1``) with shape ``(n_samples,)``. Both
        classes must exist. The class copies and freezes the array.
    candidate :
        Scores under test with shape ``(n_samples,)``. The minuend uses
        ``statistic = AUROC(candidate) - AUROC(reference)``. The class copies
        and freezes the array.
    reference :
        Provide baseline scores with shape ``(n_samples,)``. The test
        subtracts these scores. The class copies and freezes the array.
    inference :
        ``"asymptotic"`` is the default. It uses the paired midrank
        covariance with a normal-theory p-value. ``"permutation"``
        swaps candidate and reference within each observation.
        Configure it with :meth:`set_permutation`.

    Notes
    -----
    Order is positional. ``alternative="greater"`` tests whether the
    candidate AUROC is higher than the reference AUROC;
    ``"less"`` tests whether it is lower. The default asymptotic method
    uses a paired covariance estimate and a normal reference distribution.
    The permutation method swaps candidate and reference predictions
    within each case; its null is within-case exchangeability.

    See Also
    --------
    MannWhitneyU : Two-sample permutation test of rank separation.
    Dsos : One-sided tail-weighted test in a defined harm direction.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> y_true = np.array([0, 0, 0, 1, 1, 1])
    >>> candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    >>> reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])
    >>> test = ss.DeLong(y_true, candidate, reference)
    >>> result = test(alternative="greater")
    >>> result.test_name
    'DeLong (asymptotic)'
    >>> round(float(result.statistic), 3)
    0.222
    >>> round(float(result.pvalue), 3)
    0.143
    >>> round(float(result.extra["auroc"]["candidate"]), 3)
    1.0
    >>> round(float(result.extra["auroc"]["reference"]), 3)
    0.778
    >>> perm = ss.DeLong(
    ...     y_true, candidate, reference, inference="permutation"
    ... ).set_permutation(seed=42, n_permutations=64)
    >>> presult = perm(alternative="greater")
    >>> presult.test_name
    'DeLong (permutation)'
    >>> round(float(presult.statistic), 3)
    0.222
    >>> round(float(presult.pvalue), 3)
    0.062
    >>> presult.alternative
    'greater'
    """

    def __init__(
        self,
        y_true: NDArray[np.int_],
        candidate: NDArray[np.float64],
        reference: NDArray[np.float64],
        inference: Literal["permutation", "asymptotic"] = "asymptotic",
    ) -> None:
        super().__init__(y_true, candidate, reference, inference)

    def __call__(
        self,
        alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    ) -> TestResult:
        """Compare AUROC values of candidate against reference.

        Parameters
        ----------
        alternative :
            Tested direction. ``"two-sided"`` tests any difference.
            ``"greater"`` tests higher candidate AUROC. ``"less"`` tests
            lower candidate AUROC.

        Returns
        -------
        TestResult
            The call dispatches on ``inference``. Asymptotic results use
            ``test_name="DeLong (asymptotic)"``. Their ``extra`` carries
            per-scorer ``auroc``, ``se``, and ``z``. Permutation results
            use ``test_name="DeLong (permutation)"``. Their ``extra``
            carries read-only ``"null"``, ``"n_permutations"``, and
            per-scorer ``"auroc"``.

        Raises
        ------
        ValueError
            If `alternative` is not ``"two-sided"``, ``"greater"``, or
            ``"less"``.
        """
        if alternative not in ("two-sided", "greater", "less"):
            raise ValueError(
                f"alternative must be 'two-sided', 'greater', or 'less', "
                f"got {alternative!r}"
            )
        if self._inference == "permutation":
            return self._permutation(alternative)
        return self._asymptotic(alternative)

    def _asymptotic(
        self, alternative: Literal["two-sided", "greater", "less"]
    ) -> TestResult:
        """Return the normal-theory comparison from midrank covariance."""
        diff, se, z, auc_c, auc_r = _delong_moments(
            self.y_true, self._candidate, self._reference
        )
        if alternative == "two-sided":
            pvalue = float(2.0 * norm.sf(abs(z)))
        elif alternative == "greater":
            pvalue = float(norm.sf(z))
        else:
            pvalue = float(norm.cdf(z))
        return TestResult(
            pvalue=pvalue,
            statistic=diff,
            test_name="DeLong (asymptotic)",
            alternative=alternative,
            extra={
                "auroc": {"candidate": auc_c, "reference": auc_r},
                "se": se,
                "z": float(z),
            },
        )

    def _permutation(
        self, alternative: Literal["two-sided", "greater", "less"]
    ) -> TestResult:
        """Return the paired swap null.

        Labels stay fixed. Unordered score pairs stay fixed.
        ``permutation_type="samples"`` swaps candidate and reference
        within each observation.
        """
        m, n, auc_c, auc_r, pos = self._paired_aurocs()

        def vec_stat(
            c: NDArray[np.float64], r: NDArray[np.float64], axis: int = -1
        ) -> NDArray[np.float64]:
            cc = np.asarray(c)
            rr = np.asarray(r)
            rc = rankdata(cc, axis=-1)
            rd = rankdata(rr, axis=-1)
            denom = m * n
            base = m * (m + 1.0) / 2.0
            if rc.ndim == 1:
                return np.asarray(
                    (rc[pos].sum() - base) / denom - (rd[pos].sum() - base) / denom
                )
            return (rc[:, pos].sum(axis=1) - base) / denom - (
                rd[:, pos].sum(axis=1) - base
            ) / denom

        return self._run_swap_permutations(
            vec_stat,
            alternative,
            "DeLong (permutation)",
            alternative,
            auc_c,
            auc_r,
        )


class Venkatraman(_PairedScorersBase):
    """Check whether two models have different ROC curves.

    Use this test to compare the models' trade-offs across cutoffs on the
    same cases with known outcomes. It does not say which model is better.

    Parameters
    ----------
    y_true :
        Binary labels (``0``/``1``) with shape ``(n_samples,)``. Both
        classes must exist. The class copies and freezes the array.
    candidate :
        Scores under test with shape ``(n_samples,)``. The class copies
        and freezes the array.
    reference :
        Baseline scores with shape ``(n_samples,)``. The class copies
        and freezes the array.
    inference :
        ``"permutation"`` is the default and the sole implemented mode.
        It swaps candidate and reference within each observation.
        ``"asymptotic"`` is not implemented. A call with it raises.
        Configure permutation randomness with :meth:`set_permutation`.

    Notes
    -----
    The test compares paired empirical ROC curves, not only their AUROC
    values. Equal AUROC values do not mean identical curves. The statistic
    is the summed absolute gap between the curves at rank thresholds. It
    is non-negative and symmetric, and equals ``0.0`` for identical
    scorers. The permutation null swaps candidate and reference within
    each observation. A small p-value is evidence against within-case
    exchangeability; it does not mean one model has higher AUROC. Compare
    AUROC values with `DeLong`.

    See Also
    --------
    DeLong : Paired comparison of AUROC values.
    Dsos : One-sided tail-weighted test in a defined harm direction.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> y_true = np.array([0, 0, 0, 1, 1, 1])
    >>> candidate = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    >>> reference = np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])
    >>> test = ss.Venkatraman(
    ...     y_true, candidate, reference
    ... ).set_permutation(seed=42, n_permutations=32)
    >>> result = test()
    >>> result.test_name
    'Venkatraman (permutation)'
    >>> round(float(result.statistic), 3)
    4.0
    >>> round(float(result.pvalue), 3)
    0.333
    >>> round(float(result.extra["auroc"]["candidate"]), 3)
    1.0
    """

    def __init__(
        self,
        y_true: NDArray[np.int_],
        candidate: NDArray[np.float64],
        reference: NDArray[np.float64],
        inference: Literal["permutation", "asymptotic"] = "permutation",
    ) -> None:
        super().__init__(y_true, candidate, reference, inference)

    def __call__(self) -> TestResult:
        """Run the test for the selected ``inference``.

        Returns
        -------
        TestResult
            It holds ``test_name="Venkatraman (permutation)"`` and
            ``alternative="two-sided"``. ``statistic`` equals the
            observed summed gap. ``extra`` carries read-only ``"null"``,
            ``"n_permutations"``, and per-scorer ``"auroc"``.

        Raises
        ------
        NotImplementedError
            If ``inference="asymptotic"``. This package implements only
            the permutation null for ``Venkatraman``.
        """
        if self._inference != "permutation":
            raise NotImplementedError(
                "inference='asymptotic' is not implemented for Venkatraman; "
                "use the permutation test instead"
            )
        _, _, auc_c, auc_r, pos = self._paired_aurocs()
        thresholds = np.arange(1, self._y_true.size + 1)

        def vec_stat(
            c: NDArray[np.float64], r: NDArray[np.float64], axis: int = -1
        ) -> NDArray[np.float64]:
            cc = np.asarray(c)
            rr = np.asarray(r)
            if cc.ndim == 1:
                return np.asarray(_roc_curve_gap(pos, cc, rr))
            r_ranks = rankdata(cc, axis=-1)
            s_ranks = rankdata(rr, axis=-1)
            r_cases = np.sort(r_ranks[:, pos], axis=1)
            r_controls = np.sort(r_ranks[:, ~pos], axis=1)
            s_cases = np.sort(s_ranks[:, pos], axis=1)
            s_controls = np.sort(s_ranks[:, ~pos], axis=1)
            out = np.empty(cc.shape[0], dtype=float)
            for b in range(cc.shape[0]):
                out[b] = _summed_gap(
                    r_cases[b], r_controls[b], s_cases[b], s_controls[b], thresholds
                )
            return out

        return self._run_swap_permutations(
            vec_stat,
            "greater",
            "Venkatraman (permutation)",
            "two-sided",
            auc_c,
            auc_r,
        )
