"""Simultaneous confidence band and goodness-of-fit test for a CIF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from ._cif_frames import band_to_polars
from ._cif_stats import (
    CifDesign,
    build_cif_design,
    compute_band,
    transformed_gap,
)
from ._result import TestResult
from ._validation import (
    check_boundary_margin,
    check_level,
    check_positive_int,
    check_weighting,
    finite_1d,
    validated_cause,
    validated_events,
    validated_grid,
    validated_predicted,
)

if TYPE_CHECKING:
    import polars as pl

_DEFAULT_LEVEL = 0.95
_DEFAULT_N_BOOTSTRAP = 1999
_DEFAULT_BOUNDARY_MARGIN = 0.0
_DEFAULT_MIN_AT_RISK = 1


def _frozen_float_1d(name: str, values: NDArray) -> NDArray[np.float64]:
    arr = finite_1d(name, values).copy()
    arr.setflags(write=False)
    return arr


def _frozen_bool_1d(name: str, values: NDArray) -> NDArray[np.bool_]:
    arr = np.asarray(values, dtype=bool)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.ndim}-D")
    out = arr.copy()
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True, eq=False, init=False)
class CIFBand:
    """Simultaneous wild-bootstrap band for a competing-risks CIF.

    Create a band with ``CIF.band``. Call ``gof_test`` to compare a predicted
    CIF with the observed curve without a second bootstrap run.

    The band is a wild-bootstrap confidence band for the cause-specific
    Aalen-Johansen cumulative incidence function. It uses ``Poisson(1) - 1``
    multipliers on the observed event contributions, following Beyersmann,
    Di Termini, and Pauly (2013).

    The class is factory-only: ``CIFBand(...)`` raises
    ``TypeError``. All public arrays are read-only. Equality compares public
    fields. The class is intentionally unhashable because it holds arrays.

    Attributes
    ----------
    grid :
        Evaluation times requested by the caller.
    estimate :
        Observed Aalen-Johansen CIF at ``grid``.
    lower :
        Lower simultaneous band limit, clipped to ``[0, 1]``.
    upper :
        Upper simultaneous band limit, clipped to ``[0, 1]``.
    level :
        Simultaneous confidence level in ``(0, 1)``.
    weighting :
        Weight family: ``"equal_precision"`` (default) or
        ``"hall_wellner"``.
    cause :
        Cause code for the estimated CIF.
    evaluated :
        Boolean mask of grid points that enter the band critical value and
        ``gof_test``. Requires positive standard error, an interior estimate,
        and enough subjects at risk.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> times = np.array([1.0, 2.0, 3.0, 4.0])
    >>> events = np.array([1, 2, 1, 0])
    >>> cif = ss.CIF(times, events)
    >>> band = cif.band(
    ...     grid=np.array([1.0, 2.0, 3.0]),
    ...     cause=1,
    ...     seed=12345,
    ...     n_bootstrap=99,
    ... )
    >>> band.grid.shape
    (3,)
    >>> band.evaluated.tolist()
    [True, True, True]
    >>> result = band.gof_test(band.estimate)
    >>> result.test_id
    'cif_gof'
    >>> result.method
    'wild_bootstrap'
    """

    grid: NDArray[np.float64]
    estimate: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    level: float
    weighting: Literal["equal_precision", "hall_wellner"]
    cause: int
    evaluated: NDArray[np.bool_]
    _se: NDArray[np.float64]
    _maxima: NDArray[np.float64]
    _n: int

    def __post_init__(self) -> None:
        """Freeze array inputs and validate public field shapes."""
        for name in ("grid", "estimate", "lower", "upper"):
            object.__setattr__(self, name, _frozen_float_1d(name, getattr(self, name)))
        evaluated = _frozen_bool_1d("evaluated", self.evaluated)
        if evaluated.shape != self.grid.shape:
            raise ValueError(
                f"evaluated has length {evaluated.size}"
                f" but grid has length {self.grid.size}"
            )
        object.__setattr__(self, "evaluated", evaluated)
        if not (
            self.estimate.shape
            == self.lower.shape
            == self.upper.shape
            == self.grid.shape
        ):
            raise ValueError(
                "grid, estimate, lower, and upper must have the same shape"
            )
        object.__setattr__(self, "level", check_level(self.level))
        object.__setattr__(self, "weighting", check_weighting(self.weighting))
        object.__setattr__(self, "cause", check_positive_int("cause", self.cause))
        se = _frozen_float_1d("se", self._se)
        if se.shape != self.grid.shape:
            raise ValueError(
                f"se has length {se.size} but grid has length {self.grid.size}"
            )
        object.__setattr__(self, "_se", se)
        object.__setattr__(self, "_maxima", _frozen_float_1d("maxima", self._maxima))
        object.__setattr__(self, "_n", check_positive_int("n", self._n))

    @classmethod
    def _create(
        cls,
        *,
        grid: NDArray,
        estimate: NDArray,
        lower: NDArray,
        upper: NDArray,
        level: float,
        weighting: Literal["equal_precision", "hall_wellner"],
        cause: int,
        evaluated: NDArray,
        se: NDArray,
        maxima: NDArray,
        n: int,
    ) -> CIFBand:
        """Build a band from ``CIF.band`` and its cached bootstrap state."""
        result = object.__new__(cls)
        object.__setattr__(result, "grid", grid)
        object.__setattr__(result, "estimate", estimate)
        object.__setattr__(result, "lower", lower)
        object.__setattr__(result, "upper", upper)
        object.__setattr__(result, "level", level)
        object.__setattr__(result, "weighting", weighting)
        object.__setattr__(result, "cause", cause)
        object.__setattr__(result, "evaluated", evaluated)
        object.__setattr__(result, "_se", se)
        object.__setattr__(result, "_maxima", maxima)
        object.__setattr__(result, "_n", n)
        result.__post_init__()
        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CIFBand):
            return NotImplemented
        return bool(
            np.array_equal(self.grid, other.grid)
            and np.array_equal(self.estimate, other.estimate)
            and np.array_equal(self.lower, other.lower)
            and np.array_equal(self.upper, other.upper)
            and self.level == other.level
            and self.weighting == other.weighting
            and self.cause == other.cause
            and np.array_equal(self.evaluated, other.evaluated)
        )

    def __repr__(self) -> str:
        return (
            "CIFBand("
            f"grid=array(shape={self.grid.shape}), cause={self.cause}, "
            f"weighting={self.weighting!r}, level={self.level})"
        )

    def gof_test(self, predicted: NDArray) -> TestResult:
        """Compare a predicted marginal CIF with the observed curve.

        Accept a single marginal predicted CIF with shape ``(grid.size,)``.
        The test statistic is the largest absolute weighted gap on the
        log-log transformed scale over grid points marked in ``evaluated``.
        The p-value compares that statistic with the cached wild-bootstrap
        maxima for ``self.weighting``. The test is two-sided.

        Parameters
        ----------
        predicted :
            Marginal predicted CIF with shape ``(grid.size,)``. Values must
            lie in ``[0, 1]`` and strictly between ``0`` and ``1`` at
            evaluated grid points. A curve that decreases over ``grid``
            emits a ``UserWarning``. A non-zero predicted CIF or observed
            estimate at grid points with ``evaluated=False`` also emits a
            ``UserWarning``; those points are omitted from the test.

        Returns
        -------
        TestResult
            Frozen result with the weighted transformed supremum statistic,
            the bootstrap p-value, ``test_id="cif_gof"``,
            ``method="wild_bootstrap"``, and ``alternative="two-sided"``.

        Notes
        -----
        The p-value is ``(1 + count) / (n_bootstrap + 1)``, where ``count``
        is the number of cached wild-bootstrap suprema at least as large as
        ``statistic``. It is never zero, and its smallest possible value is
        ``1 / (n_bootstrap + 1)``.

        The test holds ``predicted`` fixed and compares one portfolio-level
        predicted curve with the observed curve. The band's cached bootstrap
        suprema depend on the data and ``CIF.band`` options, not on
        ``predicted``, so you can reuse one band to test several predicted
        marginal curves. ``level`` sets the simultaneous band level and does
        not change the p-value.
        """
        values = validated_predicted(
            predicted,
            size=self.grid.size,
            evaluated=self.evaluated,
            estimate=self.estimate,
        )
        evaluated = self.evaluated
        gap = transformed_gap(
            self.estimate[evaluated],
            values[evaluated],
            self._se[evaluated],
            self._n,
            self.weighting,
        )
        statistic = float(gap.max())
        pvalue = float(
            (1.0 + np.count_nonzero(self._maxima >= statistic))
            / (self._maxima.size + 1)
        )
        return TestResult(
            pvalue=pvalue,
            statistic=statistic,
            test_id="cif_gof",
            method="wild_bootstrap",
            alternative="two-sided",
        )

    def to_polars(self) -> pl.DataFrame:
        """Return a long tidy Polars DataFrame for plotting.

        Requires the optional ``samesame[frames]`` extra. Install it with
        ``pip install "samesame[frames]"``. Rows are ordered by grid time.
        Each grid point contributes three rows with ``curve`` equal to
        ``"estimate"``, ``"lower"``, or ``"upper"``. The columns are
        ``time``, ``curve``, ``value``, ``evaluated``, ``cause``, ``level``,
        and ``weighting``, for ``3 * grid.size`` rows.
        """
        return band_to_polars(self)


@dataclass(frozen=True, slots=True, eq=False)
class CIF:
    """Competing-risks data for cause-specific cumulative incidence bands.

    Stores read-only copies of ``times`` and ``events``. Call ``band`` to
    estimate the cause-specific CIF and construct a simultaneous confidence
    band. Independent right-censoring is allowed; competing events are handled
    by the Aalen-Johansen estimator. Left-truncation is not supported.

    Parameters
    ----------
    times :
        Follow-up or event times with shape ``(n,)``. Values must be
        positive and finite.
    events :
        Integer cause codes with shape ``(n,)``. ``0`` means censored and
        positive integers name competing causes.

    Examples
    --------
    >>> import numpy as np
    >>> import samesame as ss
    >>> cif = ss.CIF(
    ...     np.array([1.0, 2.0, 3.0, 4.0]),
    ...     np.array([1, 2, 1, 0]),
    ... )
    >>> cif.band(
    ...     grid=np.array([1.0, 2.0, 3.0]),
    ...     cause=1,
    ...     seed=12345,
    ...     n_bootstrap=99,
    ... ).evaluated.tolist()
    [True, True, True]
    """

    times: NDArray[np.float64]
    events: NDArray[np.int_]

    def __post_init__(self) -> None:
        """Validate and freeze the study times and event codes."""
        times = _frozen_float_1d("times", self.times)
        if (times <= 0.0).any():
            raise ValueError("times must contain only positive values")
        events = validated_events(self.events)
        if events.size != times.size:
            raise ValueError(
                f"times has length {times.size} but events has length {events.size}"
            )
        events.setflags(write=False)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "events", events)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CIF):
            return NotImplemented
        return np.array_equal(self.times, other.times) and np.array_equal(
            self.events, other.events
        )

    def __repr__(self) -> str:
        return f"CIF(n={self.times.size})"

    def band(
        self,
        *,
        grid: NDArray,
        cause: int,
        weighting: Literal["equal_precision", "hall_wellner"] = "equal_precision",
        boundary_margin: float = _DEFAULT_BOUNDARY_MARGIN,
        min_at_risk: int = _DEFAULT_MIN_AT_RISK,
        level: float = _DEFAULT_LEVEL,
        seed: np.random.Generator | int | np.random.SeedSequence | None = 0,
        n_bootstrap: int = _DEFAULT_N_BOOTSTRAP,
    ) -> CIFBand:
        """Build a simultaneous wild-bootstrap band for one cause.

        The observed curve is the Aalen-Johansen cumulative incidence
        function for ``cause``. The simultaneous band uses the wild bootstrap
        of Beyersmann, Di Termini, and Pauly (2013) with ``Poisson(1) - 1``
        multipliers on the log-log transformed CIF. Standard-normal
        multipliers are not implemented.

        Parameters
        ----------
        grid :
            Strictly increasing positive evaluation times with shape
            ``(m,)``. Every value must not exceed ``max(times)``. Only grid
            points with positive standard error,
            ``boundary_margin < estimate < 1 - boundary_margin``, and at least
            ``min_at_risk`` subjects at risk enter the band critical value
            and ``gof_test``.
        cause :
            Positive cause code to estimate. Required; it must occur in
            ``events``.
        weighting :
            Weight family for the log-log transformed process.
            ``"equal_precision"`` (default) uses the equal-precision weights
            of Lin (1997); ``"hall_wellner"`` uses Hall-Wellner weights.
        boundary_margin :
            Interior trimming threshold in ``[0, 0.5)``. Grid points must
            have ``boundary_margin < estimate < 1 - boundary_margin`` to be
            evaluated. Defaults to ``0.0``, which requires
            ``0 < estimate < 1``.
        min_at_risk :
            Minimum number at risk for a grid point to be evaluated. Must be
            an integer at least ``1``. Defaults to ``1``.
        level :
            Simultaneous confidence level in ``(0, 1)``. Defaults to ``0.95``.
        seed :
            Random state: ``None``, ``int``, ``numpy.random.Generator``, or
            ``numpy.random.SeedSequence``. Defaults to ``0`` for a repeatable
            run. Pass ``None`` for a non-repeatable run.
        n_bootstrap :
            Number of wild-bootstrap replicates. Must be an integer at least
            ``1``. Defaults to ``1999``.

        Returns
        -------
        CIFBand
            Frozen band with ``grid``, ``estimate``, ``lower``, ``upper``,
            ``level``, ``weighting``, ``cause``, and ``evaluated``. All public
            arrays are read-only. Call ``band.gof_test(predicted)`` to test a
            marginal predicted CIF against the observed curve.

        Notes
        -----
        Let ``phi(x) = log(-log(1 - x))`` and ``rho^2(t) =
        n * se(t)^2 / (1 - F(t))^2``. The equal-precision and Hall-Wellner
        weights are ``g1(t) = -log(1 - F(t)) / sqrt(rho^2(t))`` and
        ``g2(t) = -log(1 - F(t)) / (1 + rho^2(t))``. Here ``se(t)`` is the
        plug-in standard error from the Lin (1997) and Beyersmann et al.
        (2013) event-contribution representation, not a finite-sample-corrected
        Aalen variance estimator. Other software can therefore report
        different small-sample standard errors and pointwise intervals; the
        standard errors agree asymptotically. Each bootstrap replicate
        draws one multiplier per subject and applies it to the event-by-grid
        coefficients. The band critical value is the empirical ``level``
        quantile of the supremum of the corresponding weighted bootstrap
        process. Band limits are back-transformed from the log-log scale and
        clipped to ``[0, 1]``. Grid points outside the interior set keep
        zero-width limits at the estimate and do not enter the band critical
        value or the ``gof_test`` statistic.

        The band covers the observed CIF; ``gof_test`` compares a predicted
        marginal curve with that observed curve over the evaluated grid.

        References
        ----------
        Beyersmann, J., Di Termini, S., and Pauly, M. (2013). Weak convergence
        of the wild bootstrap for the Aalen-Johansen estimator of the
        cumulative incidence function of a competing risk. *Scandinavian
        Journal of Statistics*, 40(3), 387-402.

        Lin, D. Y. (1997). Non-parametric inference for cumulative incidence
        functions in competing risks studies. *Statistics in Medicine*,
        16(8), 901-910.

        Examples
        --------
        >>> import numpy as np
        >>> import samesame as ss
        >>> cif = ss.CIF(
        ...     np.array([1.0, 2.0, 3.0, 4.0]),
        ...     np.array([1, 2, 1, 0]),
        ... )
        >>> band = cif.band(
        ...     grid=np.array([1.0, 2.0, 3.0]),
        ...     cause=1,
        ...     seed=12345,
        ...     n_bootstrap=99,
        ... )
        >>> result = band.gof_test(np.array([0.25, 0.4, 0.55]))
        >>> result.test_id
        'cif_gof'
        """
        checked_cause = validated_cause(cause, self.events)
        checked_grid = validated_grid(grid, self.times)
        checked_weighting = check_weighting(weighting)
        checked_boundary_margin = check_boundary_margin(boundary_margin)
        checked_min_at_risk = check_positive_int("min_at_risk", min_at_risk)
        checked_level = check_level(level)
        checked_n_bootstrap = check_positive_int("n_bootstrap", n_bootstrap)
        design: CifDesign = build_cif_design(
            self.times, self.events, checked_cause, checked_grid
        )
        evaluated = (
            (design.se > 0.0)
            & (design.estimate > checked_boundary_margin)
            & (design.estimate < 1.0 - checked_boundary_margin)
            & (design.at_risk >= checked_min_at_risk)
        )
        if not evaluated.any():
            raise ValueError(
                "grid has no evaluated interior point; use later times, adjust "
                "boundary_margin or min_at_risk, or pass an interior grid"
            )
        lower, upper, maxima = compute_band(
            design,
            evaluated=evaluated,
            weighting=checked_weighting,
            level=checked_level,
            n_bootstrap=checked_n_bootstrap,
            seed=seed,
        )
        return CIFBand._create(
            grid=design.grid,
            estimate=design.estimate,
            lower=lower,
            upper=upper,
            level=checked_level,
            weighting=checked_weighting,
            cause=checked_cause,
            evaluated=evaluated,
            se=design.se,
            maxima=maxima,
            n=design.n,
        )
