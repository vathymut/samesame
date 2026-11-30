"""AUROC contrasts for monitoring scores.

Each test is a callable holder. Use four steps.

1. Make holder with data.
2. Configure holder.
3. Call holder.
4. Read `pvalue`.

- `MannWhitneyU` tests equal distributions (`AUROC != 0.5`).
- `Dsos` tests movement toward higher scores.
- `DeLong` compares AUROC values on shared labels.
- `Venkatraman` tests equality of paired ROC curves.

Each call returns `TestResult`.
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
