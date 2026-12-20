"""Runnable standalone script for the overprediction Prosper tutorial.

Run from the repository root with
``uv run python docs/code/credit/prosper_overpredict.py``. The inline metadata
declares the script's dependencies. The data DOI is
https://doi.org/10.17632/6r6c3fhxtd.4.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "hazardous",
#     "matplotlib",
#     "numpy",
#     "samesame>=0.7.0",
# ]
#
# [tool.ty.environment]
# root = ["."]
# ///

from __future__ import annotations

from pathlib import Path

import numpy as np
from prosper_common import (
    fit_survival_model,
    load_prosper,
    plot_monitoring,
    predicted_default_cif,
)

import samesame as ss

# --8<-- [start:over-grid]
GRID = np.arange(3.0, 25.0, 3.0)
# --8<-- [end:over-grid]
OUTPUT = Path(__file__).resolve().parents[2] / "assets" / "prosper_overpredict.svg"


def main() -> None:
    # --8<-- [start:over-load]
    data = load_prosper()
    # --8<-- [end:over-load]

    # --8<-- [start:over-split]
    # Fit on a stress-era sample; monitor the later, calmer 2009-2010 cohort.
    stress_vintage = np.flatnonzero((data["term"] == 36) & (data["vintage"] == 2007))
    development = np.sort(
        np.random.default_rng(2027).choice(stress_vintage, size=9_000, replace=False)
    )
    monitoring = np.flatnonzero(
        (data["term"] == 36) & (data["vintage"] >= 2009) & (data["vintage"] <= 2010)
    )
    # --8<-- [end:over-split]

    # --8<-- [start:over-model]
    # Fit on the 2007 stress sample; forecast the 2009-2010 monitoring cohort.
    model = fit_survival_model(data, development)
    predicted = predicted_default_cif(model, data, monitoring, GRID)
    # --8<-- [end:over-model]

    # --8<-- [start:over-band]
    # Build the observed band and test the forecast against it.
    cif = ss.CIF(data["duration"][monitoring], data["cause"][monitoring])
    band = cif.band(
        grid=GRID,
        cause=1,
        weighting="equal_precision",
        level=0.95,
        seed=12345,
        n_bootstrap=999,
    )
    result = band.gof_test(predicted)
    # --8<-- [end:over-band]

    inside = (band.lower <= predicted) & (predicted <= band.upper)
    month12 = int(np.flatnonzero(GRID == 12.0)[0])
    print(f"Development loans: {development.size}")
    print(f"Monitoring loans: {monitoring.size}")
    print(f"Predicted inside band: {inside.sum()}/{inside.size}")
    print(
        f"Default CIF at 12 months: observed={band.estimate[month12]:.3f}, "
        f"predicted={predicted[month12]:.3f}"
    )
    print(
        f"Default CIF at 24 months: observed={band.estimate[-1]:.3f}, predicted={predicted[-1]:.3f}"
    )
    print(f"GOF p-value: {result.pvalue:.4f}, statistic: {result.statistic:.2f}")

    plot_monitoring(
        band,
        predicted,
        title="Overprediction: 2007 development -> 2009-2010 monitoring",
        output=OUTPUT,
        pvalue=result.pvalue,
    )


if __name__ == "__main__":
    main()
