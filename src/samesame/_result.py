"""Fixed result type returned by every test run."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from ._validation import check_alternative, check_method, check_test_id


@dataclass(frozen=True, slots=True)
class TestResult:
    """Fixed result returned by each test run.

    Attributes
    ----------
    pvalue :
        P-value in ``[0, 1]``. Under the test's null hypothesis, it is the
        probability of a statistic at least as extreme as the observed
        statistic, using the specified alternative.
        Two-sample tests and paired permutation tests use permutation
        distributions, asymptotic ``auroc_difference`` uses a normal
        approximation, and ``cif_gof`` uses a wild-bootstrap distribution.
    statistic :
        Observed measure. ``rank_shift`` reports AUROC. ``adverse_shift``
        reports tail-weighted AUC. ``auroc_difference`` reports the
        difference ``AUROC(candidate) - AUROC(reference)``.
        ``roc_curve_difference`` reports the summed gap in total errors
        across rank thresholds. ``cif_gof`` reports the largest weighted
        gap on the log-log transformed scale between the observed
        Aalen-Johansen CIF and the predicted CIF over the evaluation grid.
    test_id :
        Test that produced the result: ``"rank_shift"``,
        ``"adverse_shift"``, ``"auroc_difference"``,
        ``"roc_curve_difference"``, or ``"cif_gof"``.
    method :
        Inference method: ``"permutation"``, ``"asymptotic"``, or
        ``"wild_bootstrap"``.
    alternative :
        Tail or direction used to assess the statistic.
        ``rank_shift`` and ``auroc_difference`` report the caller-selected
        direction. ``adverse_shift`` and ``roc_curve_difference`` always
        report ``"greater"``. ``cif_gof`` always reports ``"two-sided"``.

    Notes
    -----
    Equality compares every field. Compute extra summaries, such as AUROC
    values, from the input arrays or with another package.
    """

    pvalue: float
    statistic: float
    test_id: Literal[
        "rank_shift",
        "adverse_shift",
        "auroc_difference",
        "roc_curve_difference",
        "cif_gof",
    ]
    method: Literal["permutation", "asymptotic", "wild_bootstrap"]
    alternative: Literal["two-sided", "greater", "less"]

    def __post_init__(self) -> None:
        """Validate invariants and store plain strings."""
        object.__setattr__(self, "test_id", check_test_id(self.test_id))
        object.__setattr__(self, "method", check_method(self.method))
        direction = check_alternative(self.alternative)  # type: ignore[arg-type]
        object.__setattr__(self, "alternative", direction.value)
        if not (math.isfinite(self.pvalue) and 0.0 <= self.pvalue <= 1.0):
            raise ValueError("pvalue must be finite and in [0, 1]")
        if not math.isfinite(self.statistic):
            raise ValueError("statistic must be finite")
