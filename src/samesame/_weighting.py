"""Overlap weights and effective sample sizes."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ._validation import finite_1d

_DEFAULT_EPS = 1e-6


def _clipped_probability(name: str, values: NDArray, eps: float) -> NDArray[np.float64]:
    """Coerce probabilities to an array clipped away from 0 and 1.

    Reject values outside ``[0, 1]``. Warn and clip values that lie in
    ``[0, 1]`` but within ``eps`` of a bound. Provide calibrated
    probabilities away from the bounds.
    """
    arr = finite_1d(name, values)
    if ((arr < 0.0) | (arr > 1.0)).any():
        raise ValueError(f"{name} must contain only values in [0, 1]")
    clipped = np.clip(arr, eps, 1.0 - eps)
    if not np.array_equal(arr, clipped):
        warnings.warn(
            f"{name} clipped to [{eps:g}, {1.0 - eps:g}]; "
            "provide calibrated probabilities away from 0 and 1",
            UserWarning,
            stacklevel=3,
        )
    return clipped


def _normalized_weights(name: str, values: NDArray) -> NDArray[np.float64]:
    """Coerce user weights to a mean-normalized array."""
    arr = finite_1d(name, values)
    if (arr < 0.0).any():
        raise ValueError(f"{name} must contain only non-negative values")
    if not (arr > 0.0).any():
        raise ValueError(f"{name} must contain at least one positive weight")
    return arr / arr.mean()


@dataclass(frozen=True, slots=True, eq=False)
class OverlapWeights:
    """Overlap weights for each group.

    The constructor validates both arrays and normalizes each group to
    mean one. Use ``OverlapWeights.from_probs`` to build mean-normalized
    weights from calibrated group-membership probabilities, then pass the
    result to a two-sample function with ``overlap_weights=``. Check
    ``weights.ess`` before you interpret a weighted p-value.

    The class is intentionally unhashable because it holds arrays.

    Attributes
    ----------
    candidate :
        Mean-normalized weights for the ``candidate`` group, with one
        weight for each observation in that group.
    reference :
        Mean-normalized weights for the ``reference`` group, with one
        weight for each observation in that group.

    References
    ----------
    Li, F., Morgan, K. L., and Zaslavsky, A. M. (2018). Balancing
    covariates via propensity score weighting. *Journal of the American
    Statistical Association*, 113(521), 390–400.

    Rosenbaum, P. R., and Rubin, D. B. (1983). The central role of the
    propensity score in observational studies for causal effects.
    *Biometrika*, 70(1), 41–55.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> weights = ss.OverlapWeights.from_probs(
    ...     np.array([0.5, 0.6, 0.7, 0.8]),
    ...     np.array([0.2, 0.3, 0.4, 0.5]),
    ... )
    >>> tuple(round(value, 2) for value in weights.ess)
    (3.63, 3.63)
    """

    candidate: NDArray[np.float64]
    reference: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate and mean-normalize both weight arrays."""
        object.__setattr__(
            self,
            "candidate",
            _normalized_weights("weights.candidate", self.candidate),
        )
        object.__setattr__(
            self,
            "reference",
            _normalized_weights("weights.reference", self.reference),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OverlapWeights):
            return NotImplemented
        return np.array_equal(self.candidate, other.candidate) and np.array_equal(
            self.reference, other.reference
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"OverlapWeights(candidate=array(shape={self.candidate.shape}), "
            f"reference=array(shape={self.reference.shape}))"
        )

    @classmethod
    def from_probs(
        cls,
        p_candidate: NDArray[np.float64],
        p_reference: NDArray[np.float64],
        *,
        shrinkage: float = 0.5,
        eps: float = _DEFAULT_EPS,
    ) -> Self:
        """Return mean-normalized overlap weights from group probabilities.

        Parameters
        ----------
        p_candidate :
            Calibrated ``P(candidate | x)`` for each profile in the
            `candidate` group. Values must lie in ``[0, 1]``. Values
            within ``eps`` of a bound are clipped with a warning.
        p_reference :
            Calibrated ``P(candidate | x)`` for each profile in the
            `reference` group. Values must lie in ``[0, 1]``. Values
            within ``eps`` of a bound are clipped with a warning.
        shrinkage :
            Blend toward equal weights in ``[0, 1]``. ``0.5`` gives
            symmetric overlap weights. ``0.0`` applies the full density
            ratio. ``1.0`` gives equal weights.
        eps :
            Clip bound in ``(0, 0.5)``. Values in ``[0, 1]`` within ``eps``
            of 0 or 1 move to ``[eps, 1 - eps]``.

        Returns
        -------
        OverlapWeights
            Mean-normalized weights with ``candidate`` and ``reference``
            arrays. Pass them to a two-sample function as
            ``overlap_weights=`` and check ``weights.ess`` before testing.

        Notes
        -----
        The weights are proportional to the overlap weights of Li,
        Morgan, and Zaslavsky (2018) when ``shrinkage=0.5``.
        ``shrinkage=0`` uses the full density ratio, and ``shrinkage=1``
        returns equal weights.

        The probabilities must be out-of-fold and calibrated. The test
        keeps the estimated weights fixed, so the p-value does not account
        for uncertainty in the weights.
        """
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")
        if not 0.0 < eps < 0.5:
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        p_c = _clipped_probability("p_candidate", p_candidate, eps)
        p_r = _clipped_probability("p_reference", p_reference, eps)
        ratio_c = (1.0 - p_c) / p_c * (p_c.size / p_r.size)
        ratio_r = p_r / (1.0 - p_r) * (p_r.size / p_c.size)
        w_candidate = 1.0 / (shrinkage + (1.0 - shrinkage) / ratio_c)
        w_reference = 1.0 / (shrinkage + (1.0 - shrinkage) / ratio_r)
        return cls(candidate=w_candidate, reference=w_reference)

    @property
    def ess(self) -> tuple[float, float]:
        """Return Kish effective sizes as ``(candidate, reference)``.

        The effective size is ``(sum w) ** 2 / sum(w ** 2)``. It
        summarizes weight concentration as an equivalent equally weighted
        sample size. It is not a count of retained observations.
        """
        return (
            float(self.candidate.sum() ** 2 / (self.candidate @ self.candidate)),
            float(self.reference.sum() ** 2 / (self.reference @ self.reference)),
        )
