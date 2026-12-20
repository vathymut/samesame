"""Aalen-Johansen CIF and multiplier wild bootstrap numerics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._types import Seed, WeightingType


@dataclass(frozen=True, slots=True)
class CifDesign:
    """Precomputed event table and event-by-grid bootstrap coefficients."""

    grid: NDArray[np.float64]
    estimate: NDArray[np.float64]
    se: NDArray[np.float64]
    matrix: NDArray[np.float64]
    event_index: NDArray[np.int_]
    at_risk: NDArray[np.int_]
    n: int


def _step_at(
    unique_times: NDArray[np.float64],
    values: NDArray[np.float64],
    query: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate a right-continuous step function at query times."""
    index = np.searchsorted(unique_times, query, side="right") - 1
    out = np.zeros(query.size, dtype=float)
    keep = index >= 0
    out[keep] = values[index[keep]]
    return out


def build_cif_design(
    times: NDArray[np.float64],
    events: NDArray[np.int_],
    cause: int,
    grid: NDArray[np.float64],
) -> CifDesign:
    """Compute the Aalen-Johansen CIF and wild-bootstrap coefficient matrix.

    Risk sets count subjects with ``times >= u``. Events tied at the same
    time share the pre-jump survival and CIF values.
    """
    n = times.size
    event_mask = events > 0
    event_index = np.flatnonzero(event_mask)
    event_times = times[event_index]
    event_causes = events[event_index]

    unique_times, inverse = np.unique(event_times, return_inverse=True)
    sorted_times = np.sort(times)
    risk = (n - np.searchsorted(sorted_times, unique_times, side="left")).astype(float)
    total_counts = np.bincount(inverse).astype(float)
    cause_counts = np.bincount(
        inverse,
        weights=(event_causes == cause).astype(float),
        minlength=unique_times.size,
    )

    size = unique_times.size
    survival_before = np.empty(size, dtype=float)
    cif_before = np.empty(size, dtype=float)
    survival = 1.0
    cif = 0.0
    for position in range(size):
        survival_before[position] = survival
        cif_before[position] = cif
        count = cause_counts[position]
        cif += survival * count / risk[position]
        survival *= 1.0 - total_counts[position] / risk[position]
    cif_after = cif_before + survival_before * cause_counts / risk

    estimate = _step_at(unique_times, cif_after, grid)
    cause_one = event_causes == cause
    base = np.where(
        cause_one,
        survival_before[inverse] + cif_before[inverse],
        cif_before[inverse],
    )
    event_risk = risk[inverse]
    active = event_times[:, None] <= grid[None, :]
    coefficient = (base[:, None] - estimate[None, :]) / event_risk[:, None]
    matrix = np.where(active, coefficient, 0.0)
    se = np.sqrt(np.sum(matrix * matrix, axis=0))
    at_risk = (n - np.searchsorted(sorted_times, grid, side="left")).astype(np.int_)
    return CifDesign(
        grid=grid,
        estimate=estimate,
        se=se,
        matrix=matrix,
        event_index=event_index,
        at_risk=at_risk,
        n=n,
    )


def _neg_log_survival(estimate: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``-log(1 - estimate)`` on interior CIF values."""
    return -np.log1p(-estimate)


def _loglog(estimate: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply the log-log transform ``log(-log(1 - x))``."""
    return np.log(_neg_log_survival(estimate))


def transformed_weight(
    estimate: NDArray[np.float64],
    se: NDArray[np.float64],
    n: int,
    weighting: WeightingType,
) -> NDArray[np.float64]:
    """Return the weight multiplying the transformed observed-predicted gap."""
    neg_log = _neg_log_survival(estimate)
    if weighting == "equal_precision":
        return (1.0 - estimate) * neg_log / se
    rho_sq = n * se * se / ((1.0 - estimate) ** 2)
    return np.sqrt(n) * neg_log / (1.0 + rho_sq)


def transformed_gap(
    estimate: NDArray[np.float64],
    predicted: NDArray[np.float64],
    se: NDArray[np.float64],
    n: int,
    weighting: WeightingType,
) -> NDArray[np.float64]:
    """Return the paper's weighted transformed observed-minus-predicted gap."""
    difference = _loglog(estimate) - _loglog(predicted)
    return np.abs(transformed_weight(estimate, se, n, weighting) * difference)


def _cif_perturbation_denominator(
    estimate: NDArray[np.float64],
    se: NDArray[np.float64],
    n: int,
    weighting: WeightingType,
) -> NDArray[np.float64]:
    """Return the divisor mapping raw CIF perturbations to the test scale."""
    neg_log = _neg_log_survival(estimate)
    weight = transformed_weight(estimate, se, n, weighting)
    return (1.0 - estimate) * neg_log / weight


def wild_bootstrap_maxima(
    design: CifDesign,
    *,
    evaluated: NDArray[np.bool_],
    weighting: WeightingType,
    n_bootstrap: int,
    seed: Seed,
) -> NDArray[np.float64]:
    """Return standardized wild-bootstrap suprema, one per replicate.

    Each replicate draws ``Poisson(1) - 1`` weights for every subject and
    applies them to the observed event contributions. Replicates are
    generated one at a time in a fixed order.
    """
    matrix = design.matrix[:, evaluated]
    estimate = design.estimate[evaluated]
    denominator = _cif_perturbation_denominator(
        estimate, design.se[evaluated], design.n, weighting
    )
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_bootstrap, dtype=float)
    for replicate in range(n_bootstrap):
        multipliers = rng.poisson(1.0, size=design.n).astype(float) - 1.0
        active = multipliers[design.event_index] @ matrix
        maxima[replicate] = np.abs(active / denominator).max()
    return maxima


def compute_band(
    design: CifDesign,
    *,
    evaluated: NDArray[np.bool_],
    weighting: WeightingType,
    level: float,
    n_bootstrap: int,
    seed: Seed,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(lower, upper, maxima)`` for a CIF band design."""
    maxima = wild_bootstrap_maxima(
        design,
        evaluated=evaluated,
        weighting=weighting,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    critical = float(np.quantile(maxima, level))
    delta = critical / transformed_weight(
        design.estimate[evaluated],
        design.se[evaluated],
        design.n,
        weighting,
    )
    base = 1.0 - design.estimate[evaluated]
    lower = design.estimate.copy()
    upper = design.estimate.copy()
    lower[evaluated] = np.clip(1.0 - base ** np.exp(-delta), 0.0, 1.0)
    upper[evaluated] = np.clip(1.0 - base ** np.exp(delta), 0.0, 1.0)
    return lower, upper, maxima
