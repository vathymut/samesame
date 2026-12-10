"""Runnable standalone script for the scorer comparison tutorial.

Run from the repository root with
``uv run docs/code/credit/compare_scorers_heloc.py``. The inline metadata
declares the script's dependencies.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "liac-arff",
#     "numpy",
#     "scikit-learn>=1.4",
#     "scipy",
#     "samesame>=0.6.0",
# ]
# ///

# ruff: noqa: I001

import samesame as ss

# --8<-- [start:heloc-split]
import numpy as np
from sklearn.datasets import fetch_openml

fico = fetch_openml(data_id=45554, as_frame=False, parser="liac-arff")
X, y = fico.data, (fico.target == "Bad").astype(int)

# Credit bureau risk score: higher values mean lower risk.
bureau_col = fico.feature_names.index("ExternalRiskEstimate")
bureau = X[:, bureau_col].astype(float)
above_63 = bureau > 63

X_reference, y_reference = X[above_63], y[above_63]
X_candidate, y_candidate = X[~above_63], y[~above_63]
# --8<-- [end:heloc-split]

# --8<-- [start:heloc-risk-model]
from sklearn.ensemble import RandomForestClassifier

rf_bad = RandomForestClassifier(
    n_estimators=500,
    oob_score=True,
    random_state=12345,
    min_samples_leaf=10,
)
rf_bad.fit(X_reference, y_reference)

reference_risk = rf_bad.oob_decision_function_[:, 1].ravel()
candidate_risk = rf_bad.predict_proba(X_candidate)[:, 1].ravel()
# --8<-- [end:heloc-risk-model]

# --8<-- [start:heloc-bureau-score]
# The bureau score is the benchmark. Negate it so higher values mean higher risk.
known = ~np.isnan(X_candidate[:, bureau_col])
y_benchmark = y_candidate[known]
model_risk = candidate_risk[known]
bureau_risk = -X_candidate[known, bureau_col].astype(float)
# --8<-- [end:heloc-bureau-score]

# --8<-- [start:heloc-delong]
from sklearn.metrics import roc_auc_score

test = ss.DeLong(y_benchmark, model_risk, bureau_risk)
win_auc = test.asymptotic(alternative="greater")
print(f"DeLong, model vs bureau score: p-value {win_auc.pvalue:.4f}")
print(
    f"AUROC: model={roc_auc_score(y_benchmark, model_risk):.2f}, "
    f"bureau score={roc_auc_score(y_benchmark, bureau_risk):.2f}"
)
# --8<-- [end:heloc-delong]

# --8<-- [start:heloc-venkatraman]
test = ss.Venkatraman(y_benchmark, model_risk, bureau_risk)
win_shape = test.permutation(seed=np.random.default_rng(12345), n_permutations=9999)
print(f"Venkatraman, model vs bureau score: p-value {win_shape.pvalue:.4f}")
# --8<-- [end:heloc-venkatraman]
