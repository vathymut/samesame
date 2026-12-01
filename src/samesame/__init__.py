"""Compare groups, test a defined harm direction, and compare models.

Use one of these tests when you need to compare groups or models. Each test
object keeps the data and settings together. Use four steps:

1. Make a holder with data.
2. Configure the test.
3. Call the holder to run the test.
4. Read `pvalue`.

- `MannWhitneyU` tests whether the rank probability differs from ``0.5``.
- `Dsos` tests for a larger tail-weighted AUC in a defined harm direction.
- `DeLong` compares how well two models rank known outcomes.
- `Venkatraman` checks whether two models make different trade-offs.

Each call returns a `TestResult` with the p-value and other details.
"""

from ._common import TestResult
from ._paired import DeLong, Venkatraman
from ._two_sample import Dsos, MannWhitneyU

__all__ = [
    "DeLong",
    "Dsos",
    "MannWhitneyU",
    "TestResult",
    "Venkatraman",
]
