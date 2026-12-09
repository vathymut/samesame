"""Shared permutation engine and holder base."""

from __future__ import annotations

from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import permutation_test

from ._result import TestResult
from ._types import Alternative, Seed, VectorStat
from ._validation import check_permutation_options, finite_1d, freeze_array


class _Holder:
    """Store frozen scores and share the permutation runner."""

    __slots__ = ("_candidate", "_reference")

    # Read by the inherited ``permutation``. DeLong overrides that method and
    # passes its caller-selected alternative to ``_run`` instead.
    _alternative: ClassVar[Alternative]
    _test_name: ClassVar[str]
    # Passed to SciPy unchanged. SciPy's names read backwards: "samples"
    # swaps observations within pairs (two samples), and "pairings"
    # permutes pairings between samples (one sample).
    _permutation_type: ClassVar[Literal["pairings", "samples"]]

    def __init__(self, candidate: NDArray, reference: NDArray) -> None:
        self._candidate = freeze_array(finite_1d("candidate", candidate))
        self._reference = freeze_array(finite_1d("reference", reference))

    def _prepare(self) -> tuple[tuple[NDArray, ...], VectorStat]:
        """Return the samples and vectorized statistic for one run.

        The sample count must match ``_permutation_type``: one sample uses
        ``"pairings"`` and two samples use ``"samples"``.
        """
        raise NotImplementedError  # pragma: no cover

    @property
    def statistic(self) -> float:
        """Return the observed statistic without resampling."""
        samples, vec_stat = self._prepare()
        return float(np.asarray(vec_stat(*samples)).squeeze())

    def _run(
        self,
        alternative: Alternative,
        *,
        seed: Seed,
        n_permutations: int,
        batch: int | None,
    ) -> TestResult:
        """Run one permutation test with this holder's metadata."""
        check_permutation_options(n_permutations, batch)
        samples, vec_stat = self._prepare()
        res = permutation_test(
            samples,
            vec_stat,
            permutation_type=self._permutation_type,
            n_resamples=n_permutations,
            alternative=alternative,
            rng=seed,
            vectorized=True,
            batch=batch,
        )
        return TestResult(
            pvalue=float(res.pvalue),
            statistic=float(res.statistic),
            test_name=self._test_name,
            alternative=alternative,
        )

    def permutation(
        self,
        *,
        seed: Seed = 0,
        n_permutations: int = 9999,
        batch: int | None = None,
    ) -> TestResult:
        """Run this test with permutation inference.

        Parameters
        ----------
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
            Frozen result with the p-value, the observed statistic, the
            test name, and the alternative.

        Notes
        -----
        The test sets the permutation null. Two-sample tests permute group
        labels across the pooled scores. Paired tests swap candidate and
        reference predictions within each case. The observed configuration
        contributes to the tail count, so the p-value is never zero.

        Examples
        --------
        >>> import numpy as np
        >>> import samesame as ss
        >>> test = ss.MannWhitneyU(np.array([0.4, 0.5]), np.array([0.1, 0.2]))
        >>> result = test.permutation(seed=42, n_permutations=64)
        >>> result.test_name
        'Mann-Whitney U (permutation)'
        """
        return self._run(
            self._alternative,
            seed=seed,
            n_permutations=n_permutations,
            batch=batch,
        )
