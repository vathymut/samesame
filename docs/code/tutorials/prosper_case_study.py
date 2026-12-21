"""Run the Prosper credit-risk case study from end to end.

Run from the repository root with
``uv run --group tutorial python docs/code/tutorials/prosper_case_study.py``.
The data DOI is https://doi.org/10.17632/6r6c3fhxtd.4.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "hazardous>=0.2.0",
#     "matplotlib>=3.11.2",
#     "numpy",
#     "samesame>=0.7.0",
#     "scikit-learn>=1.4",
# ]
# ///

from __future__ import annotations

import csv
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hazardous import SurvivalBoost
from sklearn.metrics import roc_auc_score

import samesame as ss

plt.switch_backend("Agg")
plt.rcParams["svg.hashsalt"] = "samesame-prosper"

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
ASSETS = Path(__file__).resolve().parents[2] / "assets"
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


def observed_cif_band(data: dict[str, np.ndarray], rows: np.ndarray) -> ss.CIFBand:
    """Build the observed default CIF band for the chosen rows."""
    cif = ss.CIF(data["duration"][rows], data["cause"][rows])
    return cif.band(
        grid=GRID,
        cause=1,
        weighting="equal_precision",
        level=0.95,
        seed=12345,
        n_bootstrap=999,
    )


def report_scenario(
    name: str, band: ss.CIFBand, predicted: np.ndarray, result: ss.TestResult
) -> None:
    """Print the p-value, band coverage, and 24-month CIF for one check."""
    inside = (band.lower <= predicted) & (predicted <= band.upper)
    tested = int(band.evaluated.sum())
    print(
        f"{name}: p-value={result.pvalue:.4f}, "
        f"evaluated={tested}/{band.grid.size}, "
        f"inside={int((inside & band.evaluated).sum())}/{tested}"
    )
    print(
        f"{name} at 24 months: observed={band.estimate[-1]:.3f}, "
        f"predicted={predicted[-1]:.3f}"
    )


def save_svg(fig: plt.Figure, filename: str) -> None:
    """Save an SVG without the trailing whitespace from matplotlib."""
    path = ASSETS / filename
    fig.savefig(path, format="svg", metadata={"Date": None})
    lines = path.read_text().splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n")
    plt.close(fig)


def plot_scenarios(
    scenarios: list[tuple[str, ss.CIFBand, np.ndarray, ss.TestResult]],
) -> None:
    """Save the three monitoring checks as one three-panel SVG."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    for ax, (name, band, predicted, result) in zip(axes, scenarios, strict=True):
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
        ax.set_title(
            f"{name}\nGOF p-value = {result.pvalue:.4f}", loc="left", fontsize=10
        )
        ax.set_xlabel("Months on book")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        if ax is axes[0]:
            ax.set_ylabel("Default cumulative incidence")
            ax.legend(loc="upper left", frameon=False, fontsize=8)
    ASSETS.mkdir(parents=True, exist_ok=True)
    save_svg(fig, "prosper_cif_monitoring.svg")


def main() -> None:
    data = load_prosper()
    splits = build_splits(data)
    calm_development = splits["calm_development"]
    calm_holdout = splits["calm_holdout"]
    candidate = splits["candidate"]
    calm_all = splits["calm_all"]

    print(f"Calm development loans: {calm_development.size}")
    print(f"Calm holdout loans: {calm_holdout.size}")
    print(f"2011 candidate loans: {candidate.size}")
    print(f"2007 stress sample: {splits['stress_sample'].size}")

    # --8<-- [start:score-shift]
    model_calm = fit_survival_model(data, calm_development)
    reference_risk = predict_default_risk(model_calm, data, calm_holdout)
    candidate_risk = predict_default_risk(model_calm, data, candidate)
    rank = ss.rank_shift(
        candidate_risk,
        reference_risk,
        seed=np.random.default_rng(12345),
        n_permutations=9999,
    )
    harm = ss.adverse_shift(
        candidate_risk,
        reference_risk,
        seed=np.random.default_rng(12345),
        n_permutations=9999,
    )
    # --8<-- [end:score-shift]
    print(f"rank_shift: p-value={rank.pvalue:.4f}")
    print(f"adverse_shift: p-value={harm.pvalue:.4f}")

    status_observed = (data["duration"][calm_holdout] >= HORIZON) | (
        data["cause"][calm_holdout] != 0
    )
    paired_rows = calm_holdout[status_observed]
    labels = (
        (data["cause"][paired_rows] == 1) & (data["duration"][paired_rows] <= HORIZON)
    ).astype(int)
    model_incumbent = fit_survival_model(data, calm_development, names=("cscore",))
    incumbent_risk = predict_default_risk(
        model_incumbent, data, paired_rows, names=("cscore",)
    )
    challenger_risk = predict_default_risk(model_calm, data, paired_rows)
    ranking = ss.auroc_difference(
        labels,
        challenger_risk,
        incumbent_risk,
    )
    shape = ss.roc_curve_difference(
        labels,
        challenger_risk,
        incumbent_risk,
        seed=np.random.default_rng(12345),
        n_permutations=9999,
    )
    incumbent_auc = roc_auc_score(labels, incumbent_risk)
    challenger_auc = roc_auc_score(labels, challenger_risk)
    print(
        f"Paired holdout loans: {paired_rows.size}, defaults by 24 months: {labels.sum()}"
    )
    print(f"Incumbent AUROC: {incumbent_auc:.4f}")
    print(f"Challenger AUROC: {challenger_auc:.4f}")
    print(f"auroc_difference: p-value={ranking.pvalue:.4f}")
    print(f"roc_curve_difference: p-value={shape.pvalue:.4f}")

    # --8<-- [start:forecast-band]
    within_band = observed_cif_band(data, calm_holdout)
    within_predicted = predict_default_cif(model_calm, data, calm_holdout, GRID)
    within_result = within_band.gof_test(within_predicted)

    model_stress = fit_survival_model(data, splits["stress_sample"])
    calm_band = observed_cif_band(data, calm_all)
    calm_predicted = predict_default_cif(model_stress, data, calm_all, GRID)
    over_result = calm_band.gof_test(calm_predicted)

    candidate_band = observed_cif_band(data, candidate)
    candidate_predicted = predict_default_cif(model_calm, data, candidate, GRID)
    under_result = candidate_band.gof_test(candidate_predicted)
    # --8<-- [end:forecast-band]

    report_scenario("Within band", within_band, within_predicted, within_result)
    report_scenario("Overprediction", calm_band, calm_predicted, over_result)
    report_scenario(
        "Underprediction", candidate_band, candidate_predicted, under_result
    )
    plot_scenarios(
        [
            ("Within band", within_band, within_predicted, within_result),
            ("Overprediction", calm_band, calm_predicted, over_result),
            ("Underprediction", candidate_band, candidate_predicted, under_result),
        ]
    )


if __name__ == "__main__":
    main()
