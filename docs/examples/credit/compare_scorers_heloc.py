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

X_source, y_source = X[mask_high], y[mask_high]
X_target, y_target = X[~mask_high], y[~mask_high]
# --8<-- [end:heloc-split]

# --8<-- [start:heloc-risk-model]
from sklearn.ensemble import RandomForestClassifier

rf_bad = RandomForestClassifier(
    n_estimators=500,
    oob_score=True,
    random_state=12345,
    min_samples_leaf=10,
)
rf_bad.fit(X_source, y_source)

source_risk = rf_bad.oob_decision_function_[:, 1].ravel()
target_risk = rf_bad.predict_proba(X_target)[:, 1].ravel()
# --8<-- [end:heloc-risk-model]

# --8<-- [start:heloc-second-scorer]
rf_nosplit = RandomForestClassifier(
    n_estimators=500,
    oob_score=True,
    random_state=12345,
    min_samples_leaf=10,
)
rf_nosplit.fit(
    np.delete(X_source, col_split, axis=1),
    y_source,
)
target_risk_nosplit = rf_nosplit.predict_proba(np.delete(X_target, col_split, axis=1))[
    :, 1
].ravel()

ext_target = X_target[:, col_split].astype(float)
keep = ~np.isnan(ext_target)
y_ext = y_target[keep]
risk_ext = target_risk[keep]
ref_ext = -ext_target[keep]
# --8<-- [end:heloc-second-scorer]

# --8<-- [start:heloc-paired-test]
test = ss.DeLong(y_ext, risk_ext, ref_ext)
win_auc = test(alternative="greater")
print(f"Full vs single feature DeLong: p-value {win_auc.pvalue:.4f}")
print(f"AUROC pair: {win_auc.extra['auroc']}")

test = ss.Venkatraman(y_ext, risk_ext, ref_ext)
test = test.set_permutation(seed=np.random.default_rng(12345))
win_shape = test()
print(f"Full vs single feature Venkatraman: p-value {win_shape.pvalue:.4f}")

test = ss.DeLong(y_target, target_risk, target_risk_nosplit)
tie_auc = test(alternative="two-sided")
print(f"Full vs no-split DeLong: p-value {tie_auc.pvalue:.4f}")
print(f"AUROC pair: {tie_auc.extra['auroc']}")

test = ss.Venkatraman(y_target, target_risk, target_risk_nosplit)
test = test.set_permutation(seed=np.random.default_rng(12345))
tie_shape = test()
print(f"Full vs no-split Venkatraman: p-value {tie_shape.pvalue:.4f}")
# --8<-- [end:heloc-paired-test]
