"""Fixed result type returned by every test run."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ._validation import check_alternative


@dataclass(frozen=True, slots=True)
class TestResult:
    """Fixed result returned by each test run.

    Attributes
    ----------
    pvalue :
        P-value in ``[0, 1]``. Under the test's null hypothesis, it is the
        probability of a statistic at least as extreme as the observed
        statistic, using the specified alternative. It is not the
        probability that the null is true or that harm occurred. Two-sample
        tests and paired permutation tests use permutation distributions;
        asymptotic ``DeLong`` uses a normal approximation.
    statistic :
        Observed measure. ``MannWhitneyU`` reports AUROC. ``Dsos``
        reports tail-weighted AUC. ``DeLong`` reports the difference
        ``AUROC(candidate) - AUROC(reference)``. ``Venkatraman`` reports
        the summed gap in total errors across rank thresholds.
    test_name :
        Test that produced the result, as plain text.
    alternative :
        Tail or direction used to assess the statistic, as plain text.
        ``MannWhitneyU`` always reports ``"two-sided"``. ``Dsos`` and
        ``Venkatraman`` always report ``"greater"``. ``DeLong`` reports the
        caller-selected direction.

    Notes
    -----
    Equality compares every field. Compute extra summaries, such as AUROC
    values, from the arrays passed to the holder or with another package.
    """

    pvalue: float
    statistic: float
    test_name: str
    alternative: str

    def __post_init__(self) -> None:
        """Validate invariants and store plain strings."""
        # Alternative is a str subclass. Store plain str so repr and
        # doctests show 'value' instead of an enum repr.
        object.__setattr__(self, "test_name", str(self.test_name))
        object.__setattr__(self, "alternative", str(self.alternative))
        if not (math.isfinite(self.pvalue) and 0.0 <= self.pvalue <= 1.0):
            raise ValueError("pvalue must be finite and in [0, 1]")
        check_alternative(self.alternative)
