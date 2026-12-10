"""Internal type aliases and enums shared across modules."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.random import SeedSequence
from numpy.typing import NDArray

type Seed = np.random.Generator | int | SeedSequence | None


class Alternative(StrEnum):
    """Tail or direction used to assess a statistic."""

    TWO_SIDED = "two-sided"
    GREATER = "greater"
    LESS = "less"


class VectorStat(Protocol):
    """Vectorized statistic accepted by SciPy's permutation test."""

    def __call__(self, *samples: NDArray, axis: int = -1) -> NDArray[np.float64]: ...
