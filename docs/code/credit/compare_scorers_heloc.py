"""Runnable standalone script for the scorer comparison tutorial."""

# ruff: noqa: I001

import samesame as ss

# --8<-- [start:heloc-split]
import numpy as np
from sklearn.datasets import fetch_openml

fico = fetch_openml(data_id=45554, as_frame=False, parser="liac-arff")
X, y = fico.data, (fico.target == "Bad").astype(int)
col_split = fico.feature_names.index("ExternalRiskEstimate")
mask_high = X[:, col_split] > 63

X_reference, y_reference = X[mask_high], y[mask_high]
X_candidate, y_candidate = X[~mask_high], y[~mask_high]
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

# --8<-- [start:heloc-feature-baseline]
ext_candidate = X_candidate[:, col_split].astype(float)
keep = ~np.isnan(ext_candidate)
y_ext = y_candidate[keep]
risk_ext = candidate_risk[keep]
ref_ext = -ext_candidate[keep]
# --8<-- [end:heloc-feature-baseline]

# --8<-- [start:heloc-paired-test]
from sklearn.metrics import roc_auc_score

test = ss.DeLong(y_ext, risk_ext, ref_ext)
win_auc = test.asymptotic(alternative="greater")
print(f"Full vs feature baseline DeLong: p-value {win_auc.pvalue:.4f}")
print(
    f"AUROC pair: candidate={roc_auc_score(y_ext, risk_ext)} "
    f"reference={roc_auc_score(y_ext, ref_ext)}"
)

test = ss.Venkatraman(y_ext, risk_ext, ref_ext)
win_shape = test.permutation(seed=np.random.default_rng(12345), n_permutations=9999)
print(f"Full vs feature baseline Venkatraman: p-value {win_shape.pvalue:.4f}")
# --8<-- [end:heloc-paired-test]
