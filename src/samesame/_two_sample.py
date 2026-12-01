"""One score compared between source and target samples."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid
from scipy.stats import permutation_test
from sklearn.metrics import roc_auc_score, roc_curve

from ._common import (
    TestResult,
    _apply_permutation_settings,
    _as_readonly,
    _as_score_vector,
    _check_inference,
    _Seed,
)

__all__ = ["Dsos", "MannWhitneyU"]


def _empirical_auroc(
    y: NDArray[np.int_],
    scores: NDArray[np.float64],
    weight: NDArray[np.float64] | None,
) -> float:
    """Return empirical AUROC for fixed scores and labels."""
    return float(roc_auc_score(y, scores, sample_weight=weight))


def _tail_weighted_auc(
    y: NDArray[np.int_],
    scores: NDArray[np.float64],
    weight: NDArray[np.float64] | None,
) -> float:
    """Return tail-weighted AUC for fixed scores and labels."""
    # drop_intermediate=False keeps every distinct threshold so the
    # vectorized null (full-grid trapezoid over fixed tie groups) matches
    # this exactly.
    fpr, tpr, _ = roc_curve(y, scores, sample_weight=weight, drop_intermediate=False)
    return float(trapezoid(tpr * (1.0 - fpr) ** 2, fpr))


def _tie_group_ends(sorted_scores: NDArray[np.float64]) -> NDArray[np.int_]:
    """Return end indices of each tied-score group."""
    return np.flatnonzero(
        np.concatenate([sorted_scores[1:] != sorted_scores[:-1], np.array([True])])
    )


def _tie_group_masses(
    cs_p: NDArray,
    cs_q: NDArray,
    ends: NDArray[np.int_],
) -> tuple[NDArray, NDArray]:
    """Return per-group positive and negative masses."""
    ends_p = cs_p[..., ends]
    ends_q = cs_q[..., ends]
    prev_p = np.zeros_like(ends_p[..., :1])
    prev_q = np.zeros_like(ends_q[..., :1])
    pg = np.diff(np.concatenate([prev_p, ends_p], axis=-1), axis=-1)
    qg = np.diff(np.concatenate([prev_q, ends_q], axis=-1), axis=-1)
    return pg, qg


def _sorted_masses(
    y: NDArray[np.int_],
    order: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> tuple[NDArray, NDArray]:
    """Return sorted positive and negative masses for labels."""
    arr = np.asarray(y)
    ys = arr[order] if arr.ndim == 1 else arr[:, order]
    if weight_sorted is None:
        p = ys
        q = 1 - ys
    else:
        p = ys * weight_sorted
        q = (1 - ys) * weight_sorted
    return p, q


class _TwoSampleBase:
    """Store scores and weights and run the shared null."""

    _TEST_NAME: Literal["Mann-Whitney U (permutation)", "D-SOS (permutation)"]
    _ALTERNATIVE: Literal["two-sided", "greater"]

    def __init__(
        self,
        source: NDArray[np.float64],
        target: NDArray[np.float64],
        inference: Literal["permutation", "asymptotic"] = "permutation",
    ) -> None:
        _check_inference(inference)
        self._source: NDArray[np.float64] = _as_readonly(
            _as_score_vector("source", source)
        )
        self._target: NDArray[np.float64] = _as_readonly(
            _as_score_vector("target", target)
        )
        self._weights: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
        self._inference: Literal["permutation", "asymptotic"] = inference
        self._seed: _Seed = None
        self._n_permutations: int = 9999
        self._batch: int | None = None

    @property
    def inference(self) -> Literal["permutation", "asymptotic"]:
        """Inference mode selected at construction."""
        return self._inference

    def set_permutation(
        self, seed: _Seed = None, n_permutations: int = 9999, batch: int | None = None
    ) -> Self:
        """Return a new holder configured for a permutation test.

        Parameters
        ----------
        seed :
            Random state used to permute group labels: ``None``, ``int``,
            ``numpy.random.Generator``, or ``numpy.random.SeedSequence``.
        n_permutations :
            Requested maximum number of label permutations. If fewer
            arrangements are available, SciPy evaluates them all.
        batch :
            Number of permutations to process in each batch. ``None``
            processes all resamples at once. Passed to
            ``scipy.stats.permutation_test`` unchanged.

        Returns
        -------
        Self
            A new holder with the same data and weights, using
            ``inference="permutation"`` and the given settings.

        Raises
        ------
        ValueError
            If ``inference`` is ``"asymptotic"`` or ``n_permutations < 1``.
        """
        obj = type(self)(self._source, self._target, self._inference)
        obj._weights = self._weights
        _apply_permutation_settings(obj, self._inference, seed, n_permutations, batch)
        return obj

    @property
    def source(self) -> NDArray[np.float64]:
        """Return reference scores.

        Returns
        -------
        NDArray[np.float64]
            Read-only array with shape ``(n_source,)``.
        """
        return self._source

    @property
    def target(self) -> NDArray[np.float64]:
        """Return scores under review.

        Returns
        -------
        NDArray[np.float64]
            Read-only array with shape ``(n_target,)``.
        """
        return self._target

    @property
    def ess(self) -> tuple[float, float] | None:
        """Return Kish effective sizes for ``(source, target)``.

        Returns
        -------
        tuple[float, float] | None
            ``(ess_source, ess_target)``, or ``None`` when unweighted.
        """
        if self._weights is None:
            return None
        s, t = self._weights
        return (float(s.sum() ** 2 / (s @ s)), float(t.sum() ** 2 / (t @ t)))

    def overlap(
        self,
        p_source: NDArray[np.float64],
        p_target: NDArray[np.float64],
        shrinkage: float = 0.0,
    ) -> Self:
        """Return a weighted copy that emphasizes profiles in both groups.

        Parameters
        ----------
        p_source :
            Calibrated probability that each `source` profile belongs to
            `target`, given its features. Shape: ``(n_source,)``. Values
            are clipped to ``[1e-6, 1 - 1e-6]``.
        p_target :
            Calibrated probability that each `target` profile belongs to
            `target`, given its features. Shape: ``(n_target,)``. Values
            are clipped to ``[1e-6, 1 - 1e-6]``.
        shrinkage :
            Blend the overlap weights toward equal weights in ``[0, 1]``.
            ``0.0`` applies full overlap weights. ``1.0`` restores the
            unweighted test.

        Returns
        -------
        Self
            A new holder of the same class with mean-normalized weights.
            It preserves the inference and permutation settings. Check
            ``.ess`` on the copy before interpreting p-values.

        Raises
        ------
        ValueError
            If `shrinkage` lies outside ``[0, 1]``. If probabilities are
            not finite 1-D vectors. If lengths differ from ``source``
            and ``target``.

        Notes
        -----
        This method is the sole weighting entry point. Check ``.ess``
        on the copy before interpreting p-values. A small ESS means the
        weighted result has lower precision.
        """
        p_s = np.clip(_as_score_vector("p_source", p_source), 1e-6, 1.0 - 1e-6)
        p_t = np.clip(_as_score_vector("p_target", p_target), 1e-6, 1.0 - 1e-6)
        if p_s.size != self._source.size:
            raise ValueError(
                f"p_source has length {p_s.size}, source has length {self._source.size}"
            )
        if p_t.size != self._target.size:
            raise ValueError(
                f"p_target has length {p_t.size}, target has length {self._target.size}"
            )
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
        ratio_s = p_s / (1.0 - p_s) * (p_s.size / p_t.size)
        ratio_t = (1.0 - p_t) / p_t * (p_t.size / p_s.size)
        w_source = 1.0 / (shrinkage + (1.0 - shrinkage) / ratio_s)
        w_target = 1.0 / (shrinkage + (1.0 - shrinkage) / ratio_t)
        obj = type(self)(self._source, self._target, self._inference)
        obj._weights = (
            _as_readonly(w_source / w_source.mean()),
            _as_readonly(w_target / w_target.mean()),
        )
        obj._seed = self._seed
        obj._n_permutations = self._n_permutations
        obj._batch = self._batch
        return obj

    def _run_label_permutations(
        self,
        observed_fn: Callable[
            [NDArray[np.int_], NDArray[np.float64], NDArray[np.float64] | None],
            float,
        ],
        sort_fn: Callable[[NDArray[np.float64]], NDArray[np.int_]],
        null_fn: Callable[
            [
                NDArray[np.int_],
                NDArray[np.int_],
                NDArray[np.float64] | None,
            ],
            Callable[..., NDArray[np.float64]],
        ],
    ) -> TestResult:
        """Run the vectorized label permutation null."""
        scores = np.concatenate((self._source, self._target))
        labels = np.repeat([0, 1], [self._source.size, self._target.size])
        weight = None if self._weights is None else np.concatenate(self._weights)
        observed = observed_fn(labels, scores, weight)
        order = sort_fn(scores)
        ends = _tie_group_ends(scores[order])
        weight_sorted = weight[order] if weight is not None else None
        vec_stat = null_fn(order, ends, weight_sorted)
        res = permutation_test(
            (labels,),
            vec_stat,
            permutation_type="pairings",
            n_resamples=self._n_permutations,
            alternative=self._ALTERNATIVE,
            rng=self._seed,
            vectorized=True,
            batch=self._batch,
        )
        return TestResult(
            pvalue=float(res.pvalue),
            statistic=observed,
            test_name=self._TEST_NAME,
            alternative=self._ALTERNATIVE,
            extra={
                "null": _as_readonly(np.asarray(res.null_distribution, dtype=float)),
                "n_permutations": self._n_permutations,
            },
        )


def _ascending_order(scores: NDArray[np.float64]) -> NDArray[np.int_]:
    """Return stable ascending order for tied scores."""
    return np.argsort(scores, kind="stable")


def _descending_order(scores: NDArray[np.float64]) -> NDArray[np.int_]:
    """Return stable descending order for tied scores."""
    return _ascending_order(-scores)


def _grouped_masses(
    y: NDArray[np.int_],
    order: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
    ends: NDArray[np.int_],
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Return ``(p, q, pg, qg)`` for tied groups."""
    p, q = _sorted_masses(y, order, weight_sorted)
    cs_p = np.cumsum(p, axis=-1)
    cs_q = np.cumsum(q, axis=-1)
    pg, qg = _tie_group_masses(cs_p, cs_q, ends)
    return p, q, pg, qg


def _mann_whitney_null(
    order: NDArray[np.int_],
    ends: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> Callable[..., NDArray[np.float64]]:
    """Return the vectorized AUROC null for ``permutation_test``."""

    def vec_stat(y: NDArray[np.int_], axis: int = -1) -> NDArray[np.float64]:
        p, q, pg, qg = _grouped_masses(y, order, weight_sorted, ends)
        zero = np.zeros_like(pg[..., :1])
        cum_q = np.concatenate([zero, np.cumsum(qg[..., :-1], axis=-1)], axis=-1)
        num = (pg * (cum_q + 0.5 * qg)).sum(axis=-1)
        den = p.sum(axis=-1) * q.sum(axis=-1)
        return np.asarray(num / den)

    return vec_stat


def _dsos_null(
    order: NDArray[np.int_],
    ends: NDArray[np.int_],
    weight_sorted: NDArray[np.float64] | None,
) -> Callable[..., NDArray[np.float64]]:
    """Return the vectorized tail-AUC null for ``permutation_test``."""

    def vec_stat(y: NDArray[np.int_], axis: int = -1) -> NDArray[np.float64]:
        p, q, tp_g, fp_g = _grouped_masses(y, order, weight_sorted, ends)
        tot_p = p.sum(axis=-1, keepdims=True)
        tot_q = q.sum(axis=-1, keepdims=True)
        tpr = np.concatenate(
            [
                np.zeros_like(tot_p),
                np.cumsum(tp_g, axis=-1) / tot_p,
            ],
            axis=-1,
        )
        fpr = np.concatenate(
            [
                np.zeros_like(tot_q),
                np.cumsum(fp_g, axis=-1) / tot_q,
            ],
            axis=-1,
        )
        return np.asarray(trapezoid(tpr * (1.0 - fpr) ** 2, fpr, axis=-1))

    return vec_stat


class MannWhitneyU(_TwoSampleBase):
    """Test for rank separation between two groups.

    Its statistic is the probabilistic index: the probability that a
    ``target`` value exceeds a ``source`` value, with ties counting as
    half. The two-sided test checks whether this index differs from ``0.5``.
    It can detect rank separation, but it does not test every possible
    distributional difference or say whether anyone is worse off.

    Parameters
    ----------
    source :
        Reference scores with shape ``(n_source,)``.
    target :
        Scores under review with shape ``(n_target,)``.
    inference :
        ``"permutation"`` permutes labels with scores and weights fixed.
        It is the default. ``"asymptotic"`` is not implemented. A call
        with it raises and points to ``scipy.stats.mannwhitneyu``.
        Configure permutation randomness with :meth:`set_permutation`.

    Notes
    -----
    The test labels ``source`` as ``0`` and ``target`` as ``1``. Its
    statistic is empirical AUROC, equivalent to the Mann–Whitney rank
    statistic scaled to ``[0, 1]``. The permutation null assumes group
    labels are exchangeable for the pooled scores. The test checks whether
    the probabilistic index differs from ``0.5``, including the weighted
    form when `.overlap()` weights exist.

    See Also
    --------
    Dsos : One-sided tail-weighted test in a defined harm direction.
    DeLong : Paired comparison of two models' AUROCs.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> test = ss.MannWhitneyU(np.array([0.1, 0.2]), np.array([0.4, 0.5]))
    >>> test = test.set_permutation(seed=np.random.default_rng(12345))
    >>> result = test()
    >>> result.test_name
    'Mann-Whitney U (permutation)'
    """

    _TEST_NAME: Literal["Mann-Whitney U (permutation)", "D-SOS (permutation)"] = (
        "Mann-Whitney U (permutation)"
    )
    _ALTERNATIVE: Literal["two-sided", "greater"] = "two-sided"

    def __call__(self) -> TestResult:
        """Run the test for the selected ``inference``.

        Returns
        -------
        TestResult
            It holds ``test_name="Mann-Whitney U (permutation)"`` and
            ``alternative="two-sided"``. ``statistic`` equals empirical
            AUROC with ``source`` labeled ``0`` and ``target`` labeled
            ``1``. ``extra`` carries read-only ``"null"`` and
            ``"n_permutations"``.

        Raises
        ------
        NotImplementedError
            If ``inference="asymptotic"``. Use
            ``scipy.stats.mannwhitneyu`` with ``method="asymptotic"``
            instead. This package implements only the permutation null.
        """
        if self._inference != "permutation":
            raise NotImplementedError(
                "inference='asymptotic' is not implemented for MannWhitneyU; "
                "use scipy.stats.mannwhitneyu(..., method='asymptotic') instead"
            )
        return self._run_label_permutations(
            _empirical_auroc, _ascending_order, _mann_whitney_null
        )


class Dsos(_TwoSampleBase):
    """Test for movement into a high-value range linked to harm.

    Higher values must mean more harm. Reverse the sign when lower values
    mark worse outcomes. The one-sided ``greater`` alternative tests for
    a larger tail-weighted AUC.

    Parameters
    ----------
    source :
        Reference scores with shape ``(n_source,)``.
    target :
        Scores under review with shape ``(n_target,)``.
    inference :
        ``"permutation"`` permutes labels with scores and weights fixed.
        It is the default. ``"asymptotic"`` is not implemented. A call
        with it raises. Configure permutation randomness with
        :meth:`set_permutation`.

    Notes
    -----
    The statistic integrates ``TPR * (1 - FPR)^2`` over the empirical
    ROC curve. It labels ``source`` as ``0`` and ``target`` as ``1``.
    It gives more weight to separation at high scores. The permutation
    distribution permutes labels while keeping scores and weights fixed;
    its null assumes label exchangeability. A small p-value is evidence
    against that null, not proof of real-world harm.

    See Also
    --------
    MannWhitneyU : Two-sided permutation test of rank separation.
    DeLong : Paired comparison of two models' AUROCs.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> test = ss.Dsos(np.array([0.1, 0.2]), np.array([0.4, 0.5]))
    >>> test = test.set_permutation(seed=np.random.default_rng(12345))
    >>> result = test()
    >>> result.test_name
    'D-SOS (permutation)'
    """

    _TEST_NAME: Literal["Mann-Whitney U (permutation)", "D-SOS (permutation)"] = (
        "D-SOS (permutation)"
    )
    _ALTERNATIVE: Literal["two-sided", "greater"] = "greater"

    def __call__(self) -> TestResult:
        """Run the test for the selected ``inference``.

        Returns
        -------
        TestResult
            It holds ``test_name="D-SOS (permutation)"`` and
            ``alternative="greater"``. ``statistic`` equals observed
            tail-weighted AUC. It lies in ``[0, 1]``. It is not AUROC.
            ``extra`` carries read-only ``"null"`` and
            ``"n_permutations"``.

        Raises
        ------
        NotImplementedError
            If ``inference="asymptotic"``. This package implements only
            the permutation null for ``Dsos``.
        """
        if self._inference != "permutation":
            raise NotImplementedError(
                "inference='asymptotic' is not implemented for Dsos; "
                "use the permutation test instead"
            )
        return self._run_label_permutations(
            _tail_weighted_auc, _descending_order, _dsos_null
        )
