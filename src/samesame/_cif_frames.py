"""Optional plotting-frame adapters for CIF results."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import polars as pl

    from ._cif import CIFBand


def band_to_polars(band: CIFBand) -> pl.DataFrame:
    """Return a long tidy Polars DataFrame for a CIF band.

    Rows are ordered by grid time. Each grid time contributes three rows with
    ``curve`` equal to ``"estimate"``, ``"lower"``, and ``"upper"``.
    """
    try:
        import polars as pl
    except ModuleNotFoundError as exc:
        raise ImportError(
            "polars is required for CIFBand.to_polars(); install samesame[frames]"
        ) from exc

    size = band.grid.size
    return pl.DataFrame(
        {
            "time": np.repeat(band.grid, 3),
            "curve": np.tile(np.array(["estimate", "lower", "upper"]), size),
            "value": np.column_stack((band.estimate, band.lower, band.upper)).ravel(),
            "evaluated": np.repeat(band.evaluated, 3),
            "cause": np.full(3 * size, band.cause, dtype=np.int64),
            "level": np.full(3 * size, band.level, dtype=np.float64),
            "weighting": np.full(3 * size, band.weighting),
        }
    )
