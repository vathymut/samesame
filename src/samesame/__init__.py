"""Compare candidate and reference groups, test for adverse shift, and compare models.

Each test holder keeps the input data. Permutation tests run with
``.permutation(seed=..., n_permutations=..., batch=...)``. ``DeLong`` also
accepts ``alternative=...`` and provides ``.asymptotic(alternative=...)``.
Read ``pvalue`` and ``statistic`` from the returned ``TestResult``.

- `MannWhitneyU` checks whether scores in one group tend to rank above
  those in the other.
- `Dsos` checks whether candidate scores move into the high end of a measure
  linked to harm.
- `DeLong` compares how well two models rank known outcomes.
- `Venkatraman` checks whether two models make different trade-offs.

Build overlap weights with ``Weights.from_probabilities`` and check
``weights.ess`` before testing. Each ``.permutation()`` or
``.asymptotic()`` call returns a ``TestResult`` with the p-value and
other details.
"""

from ._paired import DeLong, Venkatraman
from ._result import TestResult
from ._two_sample import Dsos, MannWhitneyU
from ._weighting import Weights

__all__ = [
    "DeLong",
    "Dsos",
    "MannWhitneyU",
    "TestResult",
    "Venkatraman",
    "Weights",
]
