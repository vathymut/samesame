"""Statistical tests for score groups, model comparison, and competing risks.

Tests return a frozen ``TestResult``. Use ``CIF.band`` and ``band.gof_test``
for competing-risks forecasts, and ``OverlapWeights.from_probs`` for
shared-support weights. Each test documents its own null and statistic.
"""

from ._cif import CIF, CIFBand
from ._paired import auroc_difference, roc_curve_difference
from ._result import TestResult
from ._two_sample import adverse_shift, rank_shift
from ._weighting import OverlapWeights

__all__ = [
    "CIF",
    "CIFBand",
    "OverlapWeights",
    "TestResult",
    "adverse_shift",
    "auroc_difference",
    "rank_shift",
    "roc_curve_difference",
]
