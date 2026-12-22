"""Run the Prosper model-comparison tutorial from end to end.

Run from the repository root with
``uv run --group tutorial python docs/code/tutorials/prosper_model_comparison.py``.
The data DOI is https://doi.org/10.17632/6r6c3fhxtd.4.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "hazardous>=0.2.0",
#     "numpy",
#     "samesame>=0.7.0",
#     "scikit-learn>=1.4",
# ]
# ///

from __future__ import annotations

import numpy as np
from prosper_setup import (  # ty: ignore[unresolved-import]
    HORIZON,
    build_splits,
    fit_survival_model,
    load_prosper,
    predict_default_risk,
)
from sklearn.metrics import roc_auc_score

import samesame as ss


def main() -> None:
    data = load_prosper()
    splits = build_splits(data)
    calm_development = splits["calm_development"]
    calm_holdout = splits["calm_holdout"]

    status_observed = (data["duration"][calm_holdout] >= HORIZON) | (
        data["cause"][calm_holdout] != 0
    )
    paired_rows = calm_holdout[status_observed]
    labels = (
        (data["cause"][paired_rows] == 1) & (data["duration"][paired_rows] <= HORIZON)
    ).astype(int)

    model_incumbent = fit_survival_model(data, calm_development, names=("cscore",))
    model_challenger = fit_survival_model(data, calm_development)
    incumbent_risk = predict_default_risk(
        model_incumbent, data, paired_rows, names=("cscore",)
    )
    challenger_risk = predict_default_risk(model_challenger, data, paired_rows)

    # --8<-- [start:model-comparison]
    ranking = ss.auroc_difference(
        labels,
        challenger_risk,
        incumbent_risk,
    )
    curves = ss.roc_curve_difference(
        labels,
        challenger_risk,
        incumbent_risk,
        seed=np.random.default_rng(12345),
        n_permutations=9999,
    )
    # --8<-- [end:model-comparison]

    print(
        f"Paired holdout loans: {paired_rows.size}, defaults by 24 months: {labels.sum()}"
    )
    print(f"Incumbent AUROC: {roc_auc_score(labels, incumbent_risk):.2f}")
    print(f"Challenger AUROC: {roc_auc_score(labels, challenger_risk):.2f}")
    print(f"auroc_difference: p-value={ranking.pvalue:.4f}")
    print(f"roc_curve_difference: p-value={curves.pvalue:.4f}")


if __name__ == "__main__":
    main()
