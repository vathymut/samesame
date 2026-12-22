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
    statistic :
        Observed measure. Its meaning depends on the test.
    test_id :
        Test that produced the result: ``"rank_shift"``,
        ``"adverse_shift"``, ``"auroc_difference"``,
        ``"roc_curve_difference"``, or ``"cif_gof"``.
    method :
        Inference method: ``"permutation"``, ``"asymptotic"``, or
        ``"wild_bootstrap"``.
    alternative :
        Direction used to assess the statistic.

    Notes
    -----
    Equality compares every field.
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
