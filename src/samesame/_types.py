"""Internal type aliases and enums shared across modules."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Protocol, get_args

import numpy as np
from numpy.random import SeedSequence
from numpy.typing import NDArray

type Seed = np.random.Generator | int | SeedSequence | None

type TestId = Literal[
    "rank_shift",
    "adverse_shift",
    "auroc_difference",
    "roc_curve_difference",
    "cif_gof",
]

type TestMethod = Literal["permutation", "asymptotic", "wild_bootstrap"]

type AlternativeStr = Literal["two-sided", "greater", "less"]

type WeightingType = Literal["equal_precision", "hall_wellner"]


class Alternative(StrEnum):
    """Tail or direction used to assess a statistic (internal)."""

    TWO_SIDED = "two-sided"
    GREATER = "greater"
    LESS = "less"


TEST_IDS: tuple[str, ...] = get_args(TestId.__value__)
TEST_METHODS: tuple[str, ...] = get_args(TestMethod.__value__)

ALLOWED_ALTERNATIVES: dict[str, tuple[Alternative, ...]] = {
    "rank_shift": (Alternative.TWO_SIDED, Alternative.GREATER, Alternative.LESS),
    "auroc_difference": (Alternative.TWO_SIDED, Alternative.GREATER, Alternative.LESS),
    "adverse_shift": (Alternative.GREATER,),
    "roc_curve_difference": (Alternative.GREATER,),
    "cif_gof": (Alternative.TWO_SIDED,),
}


class VectorStat(Protocol):
    """Vectorized statistic accepted by SciPy's permutation test."""

    def __call__(self, *samples: NDArray, axis: int = -1) -> NDArray[np.float64]: ...
