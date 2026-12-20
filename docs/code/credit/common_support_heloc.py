"""Runnable standalone script for the common-support weighting example.

Run from the repository root with
``uv run python docs/code/credit/common_support_heloc.py``. The inline metadata
declares the script's dependencies.
"""

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "liac-arff",
#     "numpy",
#     "scikit-learn>=1.4",
#     "scipy",
#     "samesame>=0.7.0",
# ]
# ///

# Snippet blocks repeat imports so that each block stands alone in the docs.
# ruff: noqa: F811, I001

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

# --8<-- [start:heloc-domain-model]
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict


def membership_probability(X_domain, labels):
    """Estimate P(candidate | profile) out of fold."""
    classifier = CalibratedClassifierCV(
        estimator=RandomForestClassifier(
            n_estimators=500,
            random_state=12345,
            min_samples_leaf=10,
        ),
        method="sigmoid",
        cv=5,
    )
    return cross_val_predict(
        classifier,
        X_domain,
        labels,
        cv=5,
        method="predict_proba",
    )[:, 1]


# --8<-- [end:heloc-domain-model]

# --8<-- [start:heloc-domain-probabilities]
labels = np.repeat([0, 1], [len(X_reference), len(X_candidate)])
X_concat = np.vstack([X_reference, X_candidate])

all_features = membership_probability(X_concat, labels)
without_bureau = membership_probability(np.delete(X_concat, bureau_col, axis=1), labels)
# --8<-- [end:heloc-domain-probabilities]

from sklearn.ensemble import RandomForestClassifier

# --8<-- [start:heloc-risk-model]
rf_bad = RandomForestClassifier(
    n_estimators=500,
    oob_score=True,
    random_state=12345,
    min_samples_leaf=10,
)
rf_bad.fit(X_reference, y_reference)

# Out-of-bag scores keep reference predictions out of sample.
reference_risk = rf_bad.oob_decision_function_[:, 1].ravel()
# Candidate rows were not used to fit the forest; these are out of sample too.
candidate_risk = rf_bad.predict_proba(X_candidate)[:, 1].ravel()
# --8<-- [end:heloc-risk-model]

# --8<-- [start:heloc-weights]
weights_all = ss.OverlapWeights.from_probs(
    all_features[labels == 1], all_features[labels == 0], shrinkage=0.5
)
weights_no_bureau = ss.OverlapWeights.from_probs(
    without_bureau[labels == 1], without_bureau[labels == 0], shrinkage=0.5
)
# --8<-- [end:heloc-weights]

# --8<-- [start:heloc-ess]
for name, weights in [
    ("All features", weights_all),
    ("Excluding the bureau score", weights_no_bureau),
]:
    ess_candidate, ess_reference = weights.ess
    print(
        f"{name}: ESS candidate {ess_candidate:.0f}/{len(X_candidate)}, "
        f"reference {ess_reference:.0f}/{len(X_reference)}"
    )
# --8<-- [end:heloc-ess]

# --8<-- [start:heloc-test]
unweighted = ss.adverse_shift(
    candidate_risk,
    reference_risk,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"Unweighted p-value: {unweighted.pvalue:.4f}")

all_weights = ss.adverse_shift(
    candidate_risk,
    reference_risk,
    overlap_weights=weights_all,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"All features p-value: {all_weights.pvalue:.4f}")

no_bureau = ss.adverse_shift(
    candidate_risk,
    reference_risk,
    overlap_weights=weights_no_bureau,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"Excluding the bureau score p-value: {no_bureau.pvalue:.4f}")
# --8<-- [end:heloc-test]
