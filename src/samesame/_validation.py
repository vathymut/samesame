"""Validation helpers for test inputs."""

from __future__ import annotations

import warnings
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from ._types import ALLOWED_ALTERNATIVES, TEST_IDS, TEST_METHODS, Alternative


def _check_choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    if value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}, got {value!r}")
    return value


def check_test_id(test_id: str) -> str:
    """Validate the test identifier and return plain ``str``."""
    return _check_choice("test_id", test_id, TEST_IDS)


def check_method(method: str) -> str:
    """Validate the inference method and return plain ``str``."""
    return _check_choice("method", method, TEST_METHODS)


def check_paired_method(method: str) -> Literal["asymptotic", "permutation"]:
    """Validate the inference method for paired tests."""
    checked = _check_choice("method", method, ("asymptotic", "permutation"))
    return cast(Literal["asymptotic", "permutation"], checked)


def _float_array(name: str, values: NDArray) -> NDArray[np.float64]:
    try:
        return np.asarray(values, dtype=float)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be array-like of numbers, got {type(values).__name__}"
        ) from exc
    except ValueError as exc:
        raise ValueError(f"{name} must contain only numbers, got {values!r}") from exc


def finite_1d(name: str, values: NDArray) -> NDArray[np.float64]:
    """Coerce values to a 1-D finite float array."""
    arr = _float_array(name, values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.ndim}-D")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def check_same_length(
    first_name: str,
    first: NDArray,
    second_name: str,
    second: NDArray,
) -> None:
    """Raise when two aligned arrays differ in length."""
    if first.size != second.size:
        raise ValueError(
            f"{first_name} has length {first.size}"
            f" but {second_name} has length {second.size}"
        )


def validated_labels(labels: NDArray) -> NDArray[np.int_]:
    """Validate binary 1-D two-class labels and return an int copy."""
    try:
        arr = np.asarray(labels)
    except ValueError as exc:
        raise ValueError(f"labels must be 1-D array-like, got {labels!r}") from exc
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1-D, got {arr.ndim}-D")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")
    if (arr == 1).sum() == 0 or (arr == 0).sum() == 0:
        raise ValueError("labels must contain both classes")
    return arr.astype(np.int_)


def check_alternative(alternative: str) -> Alternative:
    """Validate the alternative and return its enum member.

    Only exact ``str`` values are accepted. ``None``, ``Alternative``
    members, and other types raise ``TypeError``. Unknown strings raise
    ``ValueError``.
    """
    if type(alternative) is not str:
        raise TypeError(f"alternative must be str, got {type(alternative).__name__}")
    try:
        return Alternative(alternative)
    except ValueError as exc:
        raise ValueError(
            "alternative must be 'two-sided', 'greater', or 'less', "
            f"got {alternative!r}"
        ) from exc


def check_allowed(test_id: str, alternative: str) -> Alternative:
    """Validate the caller value against the test's allowed set."""
    direction = check_alternative(alternative)
    allowed = ALLOWED_ALTERNATIVES[test_id]
    if direction not in allowed:
        raise ValueError(
            f"alternative must be one of {[item.value for item in allowed]}, "
            f"got {alternative!r}"
        )
    return direction


def _real_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def check_level(level: object) -> float:
    """Validate a confidence level in ``(0, 1)``."""
    out = _real_number("level", level)
    if not np.isfinite(out) or not 0.0 < out < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    return out


def check_weighting(
    weighting: object,
) -> Literal["equal_precision", "hall_wellner"]:
    """Validate a CIF band weighting family."""
    if type(weighting) is not str:
        raise TypeError(f"weighting must be str, got {type(weighting).__name__}")
    if weighting not in {"equal_precision", "hall_wellner"}:
        raise ValueError(
            f"weighting must be 'equal_precision' or 'hall_wellner', got {weighting!r}"
        )
    return weighting


def check_boundary_margin(boundary_margin: object) -> float:
    """Validate a CIF boundary margin in ``[0, 0.5)``."""
    out = _real_number("boundary_margin", boundary_margin)
    if not np.isfinite(out) or not 0.0 <= out < 0.5:
        raise ValueError(
            f"boundary_margin must be in [0, 0.5), got {boundary_margin!r}"
        )
    return out


def check_positive_int(name: str, value: object) -> int:
    """Validate an integer option that must be at least one."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return out


def validated_events(events: NDArray) -> NDArray[np.int_]:
    values = finite_1d("events", events)
    if (values < 0.0).any():
        raise ValueError("events must contain only non-negative codes")
    if not np.array_equal(values, np.floor(values)):
        raise ValueError("events must contain only integer cause codes")
    return values.astype(np.int_)


def validated_cause(cause: object, events: NDArray[np.int_]) -> int:
    if isinstance(cause, bool) or not isinstance(cause, (int, np.integer)):
        raise TypeError(f"cause must be a positive integer, got {cause!r}")
    value = int(cause)
    if value < 1:
        raise ValueError(f"cause must be >= 1, got {cause!r}")
    if not np.any(events == value):
        raise ValueError(f"cause {value} does not occur in events")
    return value


def validated_grid(
    grid: NDArray,
    times: NDArray[np.float64],
) -> NDArray[np.float64]:
    values = finite_1d("grid", grid)
    if not (values > 0.0).all():
        raise ValueError("grid must contain only positive times")
    if values.size > 1 and not (np.diff(values) > 0.0).all():
        raise ValueError("grid must be strictly increasing")
    if values[-1] > times.max():
        raise ValueError("grid values must not exceed max(times)")
    return values


def validated_predicted(
    predicted: NDArray,
    *,
    size: int,
    evaluated: NDArray[np.bool_],
    estimate: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Validate a marginal predicted CIF for ``gof_test``."""
    values = _float_array("predicted", predicted)
    if values.shape != (size,):
        raise ValueError(f"predicted must have shape ({size},), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("predicted must contain only finite values")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("predicted must lie in [0, 1]")
    if (np.diff(values) < 0.0).any():
        warnings.warn(
            "predicted curve decreases across grid; a CIF is non-decreasing in time",
            UserWarning,
            stacklevel=3,
        )
    excluded = ~evaluated
    if excluded.any() and (
        (values[excluded] > 0.0).any() or (estimate[excluded] > 0.0).any()
    ):
        warnings.warn(
            "predicted CIF or observed estimate is non-zero at grid "
            "points that are not evaluated; those points are not "
            "included in gof_test",
            UserWarning,
            stacklevel=3,
        )
    inner = values[evaluated]
    if (inner <= 0.0).any() or (inner >= 1.0).any():
        raise ValueError(
            "predicted must lie strictly between 0 and 1 at evaluated "
            "grid points for the log-log transform; pass an interior "
            "grid to CIF.band"
        )
    return values
