"""Runnable standalone script for the underprediction Prosper tutorial.

Run from the repository root with
``uv run python docs/code/credit/prosper_underpredict.py``. The inline metadata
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

# --8<-- [start:under-grid]
GRID = np.arange(3.0, 25.0, 3.0)
# --8<-- [end:under-grid]
OUTPUT = Path(__file__).resolve().parents[2] / "assets" / "prosper_underpredict.svg"


def main() -> None:
    # --8<-- [start:under-load]
    data = load_prosper()
    # --8<-- [end:under-load]

    # --8<-- [start:under-split]
    # Fit on calmer vintages; monitor the following origination year.
    development = np.flatnonzero(
        (data["term"] == 36) & (data["vintage"] >= 2009) & (data["vintage"] <= 2010)
    )
    monitoring = np.flatnonzero((data["term"] == 36) & (data["vintage"] == 2011))
    # --8<-- [end:under-split]

    # --8<-- [start:under-model]
    # Fit on 2009-2010; forecast the 2011 monitoring cohort.
    model = fit_survival_model(data, development)
    predicted = predicted_default_cif(model, data, monitoring, GRID)
    # --8<-- [end:under-model]

    # --8<-- [start:under-band]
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
    # --8<-- [end:under-band]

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
        title="Underprediction: 2009-2010 development -> 2011 monitoring",
        output=OUTPUT,
        pvalue=result.pvalue,
    )


if __name__ == "__main__":
    main()
