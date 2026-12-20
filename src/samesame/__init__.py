"""Compare score groups, test for adverse shift, and compare models.

Call one function per question and read ``pvalue`` and ``statistic`` from
the returned ``TestResult``; for competing risks, use ``CIF.band`` and
``band.gof_test(predicted)``. Permutation tests run with ``seed=...``,
``n_permutations=...``, and ``batch=...``; ``CIF.band`` runs with
``seed=...`` and ``n_bootstrap=...``.
``rank_shift`` and ``auroc_difference`` also accept ``alternative=...``;
``auroc_difference`` selects inference with ``method=...``.

The null differs by test; read the page for each function before
you compare a p-value across packages.

- `rank_shift` (formerly `mann_whitney_u`) checks whether scores in one
  group tend to rank above those in the other. It reports AUROC, with
  `candidate` labeled 1; for unweighted samples this equals the
  Mann-Whitney U statistic divided by the product of the two group sizes.
- `adverse_shift` is the D-SOS test (also written `dsos`). It checks
  whether candidate scores move into the high end of a measure linked
  to harm.
- `auroc_difference` is DeLong's test. It compares how well two models
  rank known outcomes on shared cases.
- `roc_curve_difference` is the Venkatraman-Begg test. It checks whether
  two models make different trade-offs across ROC operating points.
- `CIF` holds competing-risks times and event codes. ``CIF(...).band(...)``
  builds a simultaneous Aalen-Johansen confidence band for one cause with a
  wild bootstrap. ``weighting="equal_precision"`` (default) or
  ``"hall_wellner"`` selects the weight family. Call ``band.gof_test(...)``
  to compare a marginal predicted cumulative incidence curve with the
  observed curve. The returned `CIFBand` is frozen; ``band.to_polars()``
  returns a long tidy Polars DataFrame when the optional ``samesame[frames]``
  extra is installed.

Build overlap weights with ``OverlapWeights.from_probs`` and check
``weights.ess`` before testing.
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
