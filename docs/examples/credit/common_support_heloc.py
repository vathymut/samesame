"""Runnable standalone script for the common-support weighting example."""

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

# --8<-- [start:heloc-domain]
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

labels = np.repeat([0, 1], [len(X_source), len(X_target)])
X_concat = np.vstack([X_source, X_target])

domain_probabilities = {}
for label, X_domain in [
    ("all features", X_concat),
    ("excluding split feature", np.delete(X_concat, col_split, axis=1)),
]:
    rf_domain = CalibratedClassifierCV(
        estimator=RandomForestClassifier(
            n_estimators=500,
            random_state=12345,
            min_samples_leaf=10,
        ),
        method="sigmoid",
        cv=5,
    )
    domain_probabilities[label] = cross_val_predict(
        rf_domain,
        X_domain,
        labels,
        cv=5,
        method="predict_proba",
    )[:, 1]
# --8<-- [end:heloc-domain]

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

# --8<-- [start:heloc-weights]
weight_sets = {}
for label, domain_prob in domain_probabilities.items():
    source_prob = domain_prob[labels == 0]
    target_prob = domain_prob[labels == 1]
    weight_sets[label] = {}
    print(f"\n{label}")
    for method, reweight in (
        ("Source-weighted", "source"),
        ("Target-weighted", "target"),
        ("Common-support", "both"),
    ):
        weights = ss.domain_weights(
            source=source_prob,
            target=target_prob,
            reweight=reweight,
            shrinkage=0.5,
        )
        weight_sets[label][method] = weights
        ess_source, ess_target = map(ss.ess, weights)
        print(
            f"{method}: ESS source {ess_source:.0f}/{len(source_prob)}, "
            f"target {ess_target:.0f}/{len(target_prob)}"
        )
# --8<-- [end:heloc-weights]

# --8<-- [start:heloc-test]
unweighted = ss.harm_pvalue(
    source=source_risk,
    target=target_risk,
    rng=np.random.default_rng(12345),
)
print(f"Unweighted p-value: {unweighted:.4f}")

for label, methods in weight_sets.items():
    print(f"\n{label}")
    for method, weights in methods.items():
        pvalue = ss.harm_pvalue(
            source=source_risk,
            target=target_risk,
            weights=weights,
            rng=np.random.default_rng(12345),
        )
        print(f"{method}: p-value {pvalue:.4f}")
# --8<-- [end:heloc-test]
