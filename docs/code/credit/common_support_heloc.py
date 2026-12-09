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

X_reference, y_reference = X[mask_high], y[mask_high]
X_candidate, y_candidate = X[~mask_high], y[~mask_high]
# --8<-- [end:heloc-split]

# --8<-- [start:heloc-domain]
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

labels = np.repeat([0, 1], [len(X_reference), len(X_candidate)])
X_concat = np.vstack([X_reference, X_candidate])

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
rf_bad.fit(X_reference, y_reference)

reference_risk = rf_bad.oob_decision_function_[:, 1].ravel()
candidate_risk = rf_bad.predict_proba(X_candidate)[:, 1].ravel()
# --8<-- [end:heloc-risk-model]

# --8<-- [start:heloc-weights]
weight_sets = {}
for label, domain_prob in domain_probabilities.items():
    reference_prob = domain_prob[labels == 0]
    candidate_prob = domain_prob[labels == 1]
    weights = ss.Weights.from_probabilities(
        candidate_prob, reference_prob, shrinkage=0.5
    )
    weighted = ss.Dsos(candidate_risk, reference_risk, weights=weights)
    weight_sets[label] = {"Common-support": weighted}
    print(f"\n{label}")
    ess_candidate, ess_reference = weights.ess
    print(
        f"Common-support: ESS candidate {ess_candidate:.0f}/{len(candidate_prob)}, "
        f"reference {ess_reference:.0f}/{len(reference_prob)}"
    )
# --8<-- [end:heloc-weights]

# --8<-- [start:heloc-test]
test = ss.Dsos(candidate_risk, reference_risk)
result = test.permutation(seed=np.random.default_rng(12345), n_permutations=9999)
print(f"Unweighted p-value: {result.pvalue:.4f}")

for label, methods in weight_sets.items():
    print(f"\n{label}")
    for name, weighted in methods.items():
        result = weighted.permutation(
            seed=np.random.default_rng(12345), n_permutations=9999
        )
        print(f"{name}: p-value {result.pvalue:.4f}")
# --8<-- [end:heloc-test]
