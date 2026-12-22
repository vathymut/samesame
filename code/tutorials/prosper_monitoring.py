"""Run the Prosper monitoring tutorial from end to end.

Run from the repository root with
``uv run --group tutorial python docs/code/tutorials/prosper_monitoring.py``.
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

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from prosper_setup import (  # ty: ignore[unresolved-import]
    GRID,
    build_splits,
    fit_survival_model,
    load_prosper,
    predict_default_cif,
    predict_default_risk,
)

import samesame as ss

plt.switch_backend("Agg")
plt.rcParams["svg.hashsalt"] = "samesame-prosper"
ASSETS = Path(__file__).resolve().parents[2] / "assets"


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


def plot_score_distributions(
    reference_risk: np.ndarray, candidate_risk: np.ndarray
) -> None:
    """Save overlapping density histograms of the two risk-score samples."""
    bins = np.linspace(0.0, 0.35, 36)
    centers = 0.5 * (bins[:-1] + bins[1:])
    reference_density, _ = np.histogram(reference_risk, bins=bins, density=True)
    candidate_density, _ = np.histogram(candidate_risk, bins=bins, density=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    for density, color in (
        (reference_density, "#1d4ed8"),
        (candidate_density, "#b45309"),
    ):
        ax.stairs(density, bins, fill=True, alpha=0.18, color=color, linewidth=0)
        ax.stairs(density, bins, color=color, linewidth=2)

    label_y = 1.18 * max(reference_density.max(), candidate_density.max())
    reference_peak = int(np.argmax(reference_density))
    candidate_peak = int(np.argmax(candidate_density))
    ax.annotate(
        "2009–2010 holdout",
        xy=(centers[reference_peak], reference_density[reference_peak]),
        xytext=(0.08, label_y),
        color="#1d4ed8",
        ha="center",
        va="bottom",
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": "#1d4ed8", "lw": 0.8},
    )
    ax.annotate(
        "2011 candidate",
        xy=(centers[candidate_peak], candidate_density[candidate_peak]),
        xytext=(0.22, label_y),
        color="#b45309",
        ha="center",
        va="bottom",
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": "#b45309", "lw": 0.8},
    )
    ax.set_xlabel("Predicted default probability by month 24")
    ax.set_xlim(0.0, 0.35)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_ylim(0.0, 1.32 * max(reference_density.max(), candidate_density.max()))
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="x", colors="#555555")
    ASSETS.mkdir(parents=True, exist_ok=True)
    save_svg(fig, "prosper_score_distributions.svg")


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

    model_calm = fit_survival_model(data, calm_development)
    reference_risk = predict_default_risk(model_calm, data, calm_holdout)
    candidate_risk = predict_default_risk(model_calm, data, candidate)

    # --8<-- [start:score-shift]
    rank = ss.rank_shift(
        candidate_risk,
        reference_risk,
        alternative="greater",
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
    plot_score_distributions(reference_risk, candidate_risk)

    model_stress = fit_survival_model(data, splits["stress_sample"])

    # --8<-- [start:forecast-band]
    scenarios = [
        ("Holdout", model_calm, calm_holdout),  # baseline
        ("Overprediction", model_stress, calm_all),  # 2007 model, calmer book
        ("Underprediction", model_calm, candidate),  # 2011 book
    ]
    results: list[tuple[str, ss.CIFBand, np.ndarray, ss.TestResult]] = []
    for name, model, rows in scenarios:
        band = ss.CIF(data["duration"][rows], data["cause"][rows]).band(
            grid=GRID,
            cause=1,
            seed=12345,
            n_bootstrap=999,
        )
        predicted = predict_default_cif(model, data, rows, GRID)
        result = band.gof_test(predicted)
        report_scenario(name, band, predicted, result)
        results.append((name, band, predicted, result))
    # --8<-- [end:forecast-band]

    plot_scenarios(results)


if __name__ == "__main__":
    main()
