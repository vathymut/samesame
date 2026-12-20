"""Shared data, survival-model, prediction, and plot helpers for Prosper tutorials."""

from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hazardous import SurvivalBoost

import samesame as ss

plt.switch_backend("Agg")

DATA_URL = (
    "https://data.mendeley.com/public-files/datasets/6r6c3fhxtd/files/"
    "2ff933e4-8a5f-488d-8b61-7d0331ce50df/file_downloaded"
)
DATA_PATH = "mendeley_jrfm/data/prosper_analysis.csv"
DATA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://data.mendeley.com/datasets/6r6c3fhxtd/4",
}
FEATURE_NAMES = ("amount", "rate", "dti", "cscore")


def load_prosper() -> dict[str, np.ndarray]:
    """Download and parse the Prosper analysis CSV into numpy arrays."""
    request = urllib.request.Request(DATA_URL, headers=DATA_HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()
    with (
        zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive,
        archive.open(DATA_PATH) as handle,
    ):
        reader = csv.DictReader(
            io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
        )
        rows = list(reader)

    def float_column(name: str) -> np.ndarray:
        return np.array([float(row[name]) if row[name] else np.nan for row in rows])

    data = {
        "duration": float_column("dur"),
        "cause": np.array([int(row["cause"]) for row in rows]),
        "term": np.array([int(row["term"]) for row in rows]),
        "vintage": np.array([int(row["vintage"]) for row in rows]),
    }
    for name in FEATURE_NAMES:
        data[name] = float_column(name)
    return data


def features(data: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """Return the application-time feature matrix for the selected rows."""
    return np.column_stack([data[name][rows] for name in FEATURE_NAMES])


def fit_survival_model(
    data: dict[str, np.ndarray],
    rows: np.ndarray,
) -> SurvivalBoost:
    """Fit the compact cause-specific CIF model on the development rows.

    The settings are fixed for reproducibility. ``ipcw_strategy="kaplan-meier"``
    keeps the tutorial fast and assumes censoring does not depend on the
    covariates; ``SurvivalBoost`` defaults to ``"alternating"``.
    """
    # --8<-- [start:fit-model]
    model = SurvivalBoost(
        n_iter=40,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        n_horizons_per_observation=1,
        n_time_grid_steps=24,
        ipcw_strategy="kaplan-meier",
        random_state=0,
        show_progressbar=False,
    )
    model.fit(
        features(data, rows),
        {"event": data["cause"][rows], "duration": data["duration"][rows]},
    )
    # --8<-- [end:fit-model]
    return model


def predicted_default_cif(
    model: SurvivalBoost,
    data: dict[str, np.ndarray],
    rows: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Return the marginal predicted default CIF across the monitoring rows."""
    curves = model.predict_cumulative_incidence(features(data, rows), times=grid)
    event_column = int(np.flatnonzero(model.event_ids_ == 1)[0])
    marginal = curves[:, event_column, :].mean(axis=0)
    return np.maximum.accumulate(marginal)


def plot_monitoring(
    band: ss.CIFBand,
    predicted: np.ndarray,
    *,
    title: str,
    output: Path,
    pvalue: float,
) -> None:
    """Plot observed CIF, simultaneous band, and predicted CIF as an SVG."""
    inside = (band.lower <= predicted) & (predicted <= band.upper)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    ax.fill_between(
        band.grid,
        band.lower,
        band.upper,
        step="post",
        color="#3b82f6",
        alpha=0.18,
        label="95% simultaneous band",
    )
    ax.step(
        band.grid,
        band.estimate,
        where="post",
        color="#1d4ed8",
        linewidth=2,
        label="Observed Aalen-Johansen CIF",
    )
    ax.step(
        band.grid,
        predicted,
        where="post",
        color="#b45309",
        linewidth=2,
        linestyle="--",
        label="Predicted default CIF",
    )
    ax.set_xlabel("Months on book")
    ax.set_ylabel("Default cumulative incidence")
    ax.set_title(f"{title}\nGOF p-value = {pvalue:.4f}", loc="left", fontsize=11)
    ax.text(
        0.99,
        0.03,
        f"Predicted inside band: {inside.sum()}/{inside.size} grid points",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#374151",
    )
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    ax.set_ylim(bottom=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", metadata={"Date": None})
    plt.close(fig)
