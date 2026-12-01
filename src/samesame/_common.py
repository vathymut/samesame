"""Shared primitives for callable tests."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.random import SeedSequence
from numpy.typing import NDArray

__all__ = ["TestResult"]


_Seed = np.random.Generator | int | SeedSequence | None


def _as_readonly(arr: NDArray) -> NDArray:
    """Return a read-only copy of the array."""
    frozen = arr.copy()
    frozen.flags.writeable = False
    return frozen


def _as_score_vector(name: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Coerce values to a 1-D finite float array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.ndim}-D")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _check_inference(inference: str) -> Literal["permutation", "asymptotic"]:
    """Validate the inference mode."""
    if inference not in ("permutation", "asymptotic"):
        raise ValueError(
            f"inference must be 'permutation' or 'asymptotic', got {inference!r}"
        )
    return inference  # type: ignore[return-value]


def _check_n_permutations(n_permutations: int) -> int:
    """Validate the resample count."""
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    return n_permutations


def _require_permutation_mode(inference: str) -> None:
    """Raise unless the holder uses permutation inference."""
    if inference != "permutation":
        raise ValueError(
            f"set_permutation requires inference='permutation', got {inference!r}"
        )


def _apply_permutation_settings(
    obj: Any,
    inference: str,
    seed: _Seed,
    n_permutations: int,
    batch: int | None,
) -> None:
    """Validate and store the permutation policy on a holder copy."""
    _require_permutation_mode(inference)
    _check_n_permutations(n_permutations)
    obj._seed = seed
    obj._n_permutations = n_permutations
    obj._batch = batch


@dataclass(frozen=True, slots=True)
class TestResult:
    """Fixed result returned by each test call.

    Attributes
    ----------
    pvalue :
        P-value in ``[0, 1]``. It measures how unusual the result is under
        the scenario tested. Sample tests and permutation paired tests
        use rearrangements; asymptotic ``DeLong`` uses a normal
        approximation.
    statistic :
        Observed measure. ``MannWhitneyU`` reports AUROC. ``Dsos``
        reports tail-weighted AUC. ``DeLong`` reports the difference
        ``AUROC(candidate) - AUROC(reference)``. ``Venkatraman`` reports
        the summed gap between the curves.
    test_name :
        Test that produced the result.
    alternative :
        Direction the test checked.
    extra :
        Per-test payload, excluded from equality. Permutation tests carry
        ``"null"`` (read-only null with shape ``(n_permutations,)``) and
        ``"n_permutations"``. Paired permutation tests add ``"auroc"``
        with per-scorer AUROC values. Asymptotic ``DeLong`` carries
        ``"auroc"``, ``"se"``, and ``"z"``. The repr summarizes arrays by
        shape.
    """

    pvalue: float
    statistic: float
    test_name: Literal[
        "Mann-Whitney U (permutation)",
        "D-SOS (permutation)",
        "DeLong (asymptotic)",
        "DeLong (permutation)",
        "Venkatraman (permutation)",
    ]
    alternative: Literal["two-sided", "greater", "less"]
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __repr__(self) -> str:
        parts = []
        for key, value in self.extra.items():
            if isinstance(value, np.ndarray):
                parts.append(f"{key}=array(shape={value.shape}, dtype={value.dtype})")
            else:
                parts.append(f"{key}={value!r}")
        inner = ", ".join(parts)
        return (
            f"TestResult(pvalue={self.pvalue!r}, statistic={self.statistic!r}, "
            f"test_name={self.test_name!r}, "
            f"alternative={self.alternative!r}, extra={{{inner}}})"
        )
