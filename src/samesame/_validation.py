"""Validation and freezing helpers for test inputs."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._types import Alternative


def freeze_array(arr: NDArray) -> NDArray:
    """Return a read-only copy of the array."""
    frozen = arr.copy()
    frozen.flags.writeable = False
    return frozen


def finite_1d(name: str, values: NDArray) -> NDArray[np.float64]:
    """Coerce values to a 1-D finite float array."""
    try:
        arr = np.asarray(values, dtype=float)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be array-like of numbers, got {type(values).__name__}"
        ) from exc
    except ValueError as exc:
        raise ValueError(f"{name} must contain only numbers, got {values!r}") from exc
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


def frozen_labels(labels: NDArray) -> NDArray[np.int_]:
    """Validate binary 1-D two-class labels and return a frozen copy."""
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
    return freeze_array(arr.astype(np.int_))


def check_alternative(alternative: str) -> Alternative:
    """Validate the alternative and return its enum member."""
    try:
        return Alternative(alternative)
    except ValueError as exc:
        raise ValueError(
            "alternative must be 'two-sided', 'greater', or 'less', "
            f"got {alternative!r}"
        ) from exc


def check_permutation_options(n_permutations: int, batch: int | None) -> None:
    """Validate resampling options shared by permutation paths."""
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    if batch is not None and batch < 1:
        raise ValueError(f"batch must be >= 1 or None, got {batch}")
