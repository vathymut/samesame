"""Shared data and model preparation for the Prosper tutorials."""

from __future__ import annotations

import csv
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from hazardous import SurvivalBoost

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
CACHE_PATH = Path(
    os.environ.get(
        "PROSPER_DATA",
        Path.home() / ".cache" / "samesame" / "prosper_analysis.csv",
    )
).expanduser()
GRID = np.arange(3.0, 25.0, 3.0)
FEATURES = ("amount", "rate", "dti", "cscore")
HORIZON = 24.0


def load_prosper() -> dict[str, np.ndarray]:
    """Download the analysis-ready Prosper CSV and return numpy arrays."""
    if not CACHE_PATH.exists():
        request = urllib.request.Request(DATA_URL, headers=DATA_HEADERS)
        with urllib.request.urlopen(request, timeout=120) as response:
            archive_bytes = response.read()
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with (
            zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive,
            archive.open(DATA_PATH) as handle,
        ):
            CACHE_PATH.write_bytes(handle.read())

    with CACHE_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    def float_column(name: str) -> np.ndarray:
        return np.array([float(row[name]) if row[name] else np.nan for row in rows])

    data = {
        "duration": float_column("dur"),
        "cause": np.array([int(row["cause"]) for row in rows]),
        "term": np.array([int(row["term"]) for row in rows]),
        "vintage": np.array([int(row["vintage"]) for row in rows]),
    }
    for name in FEATURES:
        data[name] = float_column(name)
    return data


def feature_matrix(
    data: dict[str, np.ndarray],
    rows: np.ndarray,
    names: tuple[str, ...] = FEATURES,
) -> np.ndarray:
    """Return the selected application features for the chosen rows."""
    return np.column_stack([data[name][rows] for name in names])


def fit_survival_model(
    data: dict[str, np.ndarray],
    rows: np.ndarray,
    names: tuple[str, ...] = FEATURES,
) -> SurvivalBoost:
    """Fit the cause-specific default CIF model on the development rows."""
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
        feature_matrix(data, rows, names),
        {"event": data["cause"][rows], "duration": data["duration"][rows]},
    )
    return model


def predict_default_cif(
    model: SurvivalBoost,
    data: dict[str, np.ndarray],
    rows: np.ndarray,
    grid: np.ndarray,
    names: tuple[str, ...] = FEATURES,
) -> np.ndarray:
    """Return the marginal predicted default CIF over the chosen rows."""
    curves = model.predict_cumulative_incidence(
        feature_matrix(data, rows, names), times=grid
    )
    event_column = int(np.flatnonzero(model.event_ids_ == 1)[0])
    marginal = curves[:, event_column, :].mean(axis=0)
    return np.maximum.accumulate(marginal)


def predict_default_risk(
    model: SurvivalBoost,
    data: dict[str, np.ndarray],
    rows: np.ndarray,
    names: tuple[str, ...] = FEATURES,
) -> np.ndarray:
    """Return each loan's predicted default probability by month 24."""
    curves = model.predict_cumulative_incidence(
        feature_matrix(data, rows, names), times=np.array([HORIZON])
    )
    event_column = int(np.flatnonzero(model.event_ids_ == 1)[0])
    return curves[:, event_column, 0]


def build_splits(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build the fixed cohorts used by the case study."""
    term36 = data["term"] == 36
    calm = np.flatnonzero(
        term36 & (data["vintage"] >= 2009) & (data["vintage"] <= 2010)
    )
    order = np.random.default_rng(2026).permutation(calm.size)
    cut = int(0.75 * calm.size)
    stress = np.flatnonzero(term36 & (data["vintage"] == 2007))
    stress_sample = np.sort(
        np.random.default_rng(2027).choice(stress, size=9_000, replace=False)
    )
    return {
        "calm_all": calm,
        "calm_development": calm[order[:cut]],
        "calm_holdout": calm[order[cut:]],
        "candidate": np.flatnonzero(term36 & (data["vintage"] == 2011)),
        "stress_sample": stress_sample,
    }
