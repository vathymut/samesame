from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    assert_permutation_option_guards,
    bad_scores,
    good_scores,
    labels_array,
    model_scores,
    tiny_paired,
)
from sklearn.metrics import roc_auc_score

import samesame as ss


def test_auroc_difference_agrees_with_sklearn() -> None:
    labels, s1, s2 = model_scores(size=60)
    # Ensure both classes exist for the fixed seed path.
    labels[:2] = [0, 1]
    s1[::15] = 0.5
    s2[::20] = 0.5
    a1, a2 = roc_auc_score(labels, s1), roc_auc_score(labels, s2)
    assert 0.0 < a1 < 1.0 and 0.0 < a2 < 1.0 and a1 != a2
    r = ss.auroc_difference(labels=labels, candidate=s1, reference=s2)
    assert isinstance(r, ss.TestResult)
    assert r.test_id == "auroc_difference"
    assert r.method == "asymptotic"
    assert r.statistic == pytest.approx(a1 - a2)
    assert r.alternative == "two-sided"
    assert 0.0 <= r.pvalue <= 1.0


def test_auroc_difference_tails_and_degenerate() -> None:
    labels = labels_array()
    good = good_scores()
    bad = bad_scores()
    a_good, a_bad = roc_auc_score(labels, good), roc_auc_score(labels, bad)
    r = ss.auroc_difference(labels=labels, candidate=good, reference=bad)
    assert 0.0 <= r.pvalue <= 1.0
    assert r.statistic == pytest.approx(a_good - a_bad)
    assert ss.auroc_difference(
        labels=labels, candidate=bad, reference=good
    ).statistic == pytest.approx(-r.statistic)
    assert (
        ss.auroc_difference(labels=labels, candidate=good, reference=good).pvalue == 1.0
    )
    assert (
        ss.auroc_difference(
            labels=labels, candidate=np.ones(6), reference=np.ones(6)
        ).pvalue
        == 1.0
    )
    assert (
        ss.auroc_difference(
            labels=labels, candidate=good, reference=np.full(6, 0.5)
        ).pvalue
        == 0.0
    )
    r_greater = ss.auroc_difference(
        labels=labels, candidate=good, reference=bad, alternative="greater"
    )
    r_less = ss.auroc_difference(
        labels=labels, candidate=good, reference=bad, alternative="less"
    )
    assert r_greater.pvalue == pytest.approx(r.pvalue / 2)
    assert r_greater.pvalue + r_less.pvalue == pytest.approx(1.0)
    assert ss.auroc_difference(labels=labels, candidate=good, reference=bad) == r
    assert (
        ss.auroc_difference(
            labels=labels, candidate=good, reference=bad, alternative="greater"
        )
        == r_greater
    )


def test_auroc_difference_permutation() -> None:
    labels, s1, s2 = model_scores()
    a1, a2 = roc_auc_score(labels, s1), roc_auc_score(labels, s2)
    r = ss.auroc_difference(
        labels=labels,
        candidate=s1,
        reference=s2,
        method="permutation",
        seed=42,
        n_permutations=64,
    )
    assert isinstance(r, ss.TestResult)
    assert r.test_id == "auroc_difference"
    assert r.method == "permutation"
    assert r.alternative == "two-sided"
    assert r.statistic == pytest.approx(a1 - a2)
    assert r.statistic == pytest.approx(
        ss.auroc_difference(labels=labels, candidate=s1, reference=s2).statistic
    )
    assert 0.0 < r.pvalue <= 1.0
    # Deterministic by default (seed=0); explicit seeds still work.
    assert ss.auroc_difference(
        labels=labels,
        candidate=s1,
        reference=s2,
        method="permutation",
        n_permutations=64,
    ) == ss.auroc_difference(
        labels=labels,
        candidate=s1,
        reference=s2,
        method="permutation",
        seed=0,
        n_permutations=64,
    )
    # Deterministic given the same seed.
    assert (
        ss.auroc_difference(
            labels=labels,
            candidate=s1,
            reference=s2,
            method="permutation",
            seed=42,
            n_permutations=64,
        )
        == r
    )
    r43 = ss.auroc_difference(
        labels=labels,
        candidate=s1,
        reference=s2,
        method="permutation",
        seed=43,
        n_permutations=64,
    )
    assert r.statistic == r43.statistic
    # Batching does not change the result.
    batched = ss.auroc_difference(
        labels=labels,
        candidate=s1,
        reference=s2,
        method="permutation",
        seed=42,
        n_permutations=64,
        batch=16,
    )
    assert batched == r
    # Swapping inputs negates the statistic.
    swapped = ss.auroc_difference(
        labels=labels,
        candidate=s2,
        reference=s1,
        method="permutation",
        seed=42,
        n_permutations=64,
    )
    assert swapped.statistic == pytest.approx(-r.statistic)
    assert ss.auroc_difference(
        labels=labels,
        candidate=s2,
        reference=s1,
        method="permutation",
        alternative="greater",
        seed=42,
        n_permutations=64,
    ).pvalue == pytest.approx(
        ss.auroc_difference(
            labels=labels,
            candidate=s1,
            reference=s2,
            method="permutation",
            alternative="less",
            seed=42,
            n_permutations=64,
        ).pvalue
    )
    # Identical scorers tie with p == 1.
    tie = ss.auroc_difference(
        labels=labels,
        candidate=s1,
        reference=s1,
        method="permutation",
        seed=42,
        n_permutations=32,
    )
    assert tie.statistic == pytest.approx(0.0)
    assert tie.pvalue == 1.0


def test_roc_curve_difference_permutation() -> None:
    labels, s1, s2 = model_scores()
    r = ss.roc_curve_difference(
        labels=labels, candidate=s1, reference=s2, seed=42, n_permutations=64
    )
    assert isinstance(r, ss.TestResult)
    assert r.test_id == "roc_curve_difference"
    assert r.method == "permutation"
    assert r.alternative == "greater"
    assert r.statistic >= 0.0
    assert 0.0 < r.pvalue <= 1.0
    # Deterministic given the same seed.
    assert (
        ss.roc_curve_difference(
            labels=labels, candidate=s1, reference=s2, seed=42, n_permutations=64
        )
        == r
    )
    other = ss.roc_curve_difference(
        labels=labels, candidate=s1, reference=s2, seed=43, n_permutations=64
    )
    assert other.statistic == pytest.approx(r.statistic)
    # Batching does not change the result.
    batched = ss.roc_curve_difference(
        labels=labels, candidate=s1, reference=s2, seed=42, n_permutations=64, batch=16
    )
    assert batched == r
    # Symmetric: swapping scorers keeps the statistic.
    swapped = ss.roc_curve_difference(
        labels=labels, candidate=s2, reference=s1, seed=42, n_permutations=64
    )
    assert swapped.statistic == pytest.approx(r.statistic)
    # Identical scorers tie with p == 1.
    tie = ss.roc_curve_difference(
        labels=labels, candidate=s1, reference=s1, seed=42, n_permutations=32
    )
    assert tie.statistic == pytest.approx(0.0)
    assert tie.pvalue == 1.0
    # Crossing curves with near-equal AUCs: DeLong sees no gap, Venkatraman does.
    ctrl = np.linspace(0.0, 1.0, 30)
    cross_cand = np.concatenate([ctrl, np.array([0.99] * 15 + [0.35] * 15)])
    cross_ref = np.concatenate([ctrl, np.full(30, 0.65)])
    labels_cross = np.array([0] * 30 + [1] * 30)
    assert (
        ss.auroc_difference(
            labels=labels_cross, candidate=cross_cand, reference=cross_ref
        ).pvalue
        > 0.5
    )
    assert (
        ss.auroc_difference(
            labels=labels_cross,
            candidate=cross_cand,
            reference=cross_ref,
            method="permutation",
            seed=0,
            n_permutations=256,
        ).pvalue
        > 0.2
    )
    cross = ss.roc_curve_difference(
        labels=labels_cross,
        candidate=cross_cand,
        reference=cross_ref,
        seed=0,
        n_permutations=256,
    )
    assert cross.statistic == pytest.approx(765.0)
    assert cross.pvalue < 0.05


@pytest.mark.parametrize("func", [ss.auroc_difference, ss.roc_curve_difference])
def test_invalid_inputs_paired(func) -> None:
    labels, good, bad = tiny_paired()
    # Binary labels with both classes and matching finite scores.
    with pytest.raises(ValueError):
        func(labels=np.array([0, 2, 1]), candidate=good, reference=good)
    with pytest.raises(ValueError):
        func(labels=np.array([1, 1, 1]), candidate=good, reference=good)
    with pytest.raises(ValueError):
        func(labels=labels, candidate=np.array([0.1, 0.2]), reference=good)
    with pytest.raises(ValueError):
        func(labels=labels, candidate=good, reference=np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        func(labels=labels, candidate=good, reference=np.array([0.1, np.nan, 0.3]))
    with pytest.raises(TypeError):
        func(labels=labels, candidate={"a": 1}, reference=good)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        func(labels=[[0], [1, 1]], candidate=good, reference=good)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        func(labels=np.array([[0, 1], [0, 1]]), candidate=good, reference=good)
    with pytest.raises(ValueError, match="both classes"):
        func(labels=np.array([]), candidate=np.array([]), reference=np.array([]))
    with pytest.raises(ValueError, match="must not be empty"):
        func(labels=labels, candidate=np.array([]), reference=good)
    with pytest.raises(ValueError, match="must not be empty"):
        func(labels=labels, candidate=good, reference=np.array([]))
    with pytest.raises(ValueError):
        func(labels=labels, candidate="abc", reference=good)  # type: ignore[arg-type]
    # Permutation options are validated on run.
    assert_permutation_option_guards(
        lambda **kwargs: (
            func(labels=labels, candidate=good, reference=bad, **kwargs)
            if func is ss.roc_curve_difference
            else func(
                labels=labels,
                candidate=good,
                reference=bad,
                method="permutation",
                **kwargs,
            )
        )
    )


def test_invalid_inputs_auroc_difference_options() -> None:
    labels, good, bad = tiny_paired()
    with pytest.raises(ValueError):
        ss.auroc_difference(
            labels=labels, candidate=good, reference=bad, alternative="bogus"
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ss.auroc_difference(
            labels=labels,
            candidate=good,
            reference=bad,
            method="permutation",
            alternative="bogus",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="must be str"):
        ss.auroc_difference(
            labels=labels, candidate=good, reference=bad, alternative=None
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be str"):
        ss.auroc_difference(
            labels=labels,
            candidate=good,
            reference=bad,
            method="permutation",
            alternative=None,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        ss.auroc_difference(
            labels=labels,
            candidate=good,
            reference=bad,
            method="permutation",
            alternative="greater",
            method2=object(),  # type: ignore[call-arg]
        )
    configured = ss.auroc_difference(
        labels=labels,
        candidate=good,
        reference=bad,
        method="permutation",
        seed=42,
        n_permutations=16,
    )
    assert isinstance(configured, ss.TestResult)
    assert configured.test_id == "auroc_difference"
    assert configured.method == "permutation"
    # Asymptotic ignores resampling options.
    assert ss.auroc_difference(
        labels=labels, candidate=good, reference=bad, seed=42
    ) == ss.auroc_difference(labels=labels, candidate=good, reference=bad)


def test_roc_curve_difference_fixed_direction() -> None:
    labels, candidate, reference = tiny_paired()
    assert (
        ss.roc_curve_difference(
            labels=labels, candidate=candidate, reference=reference, n_permutations=16
        ).alternative
        == "greater"
    )
    # No alternative parameter: one-sided by design.
    with pytest.raises(TypeError):
        ss.roc_curve_difference(
            labels=labels,
            candidate=candidate,
            reference=reference,
            alternative="greater",
            n_permutations=16,  # type: ignore[call-arg]
        )


def _manual_pvalue(
    test_func,
    labels: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    alternative: str,
) -> float:
    """Return the exact p-value from all within-case swaps."""

    def statistic(c: np.ndarray, r: np.ndarray) -> float:
        if test_func is ss.auroc_difference:
            return ss.auroc_difference(
                labels=labels,
                candidate=c,
                reference=r,
                method="permutation",
                seed=0,
                n_permutations=1,
            ).statistic
        return ss.roc_curve_difference(
            labels=labels,
            candidate=c,
            reference=r,
            seed=0,
            n_permutations=1,
        ).statistic

    values = []
    for mask in np.ndindex(*(2,) * labels.size):
        swap = np.array(mask, dtype=bool)
        c = np.where(swap, reference, candidate)
        r = np.where(swap, candidate, reference)
        values.append(statistic(c, r))
    values = np.asarray(values)
    observed = statistic(candidate, reference)
    gamma = np.finfo(float).eps * 100 * abs(observed)
    p_less = np.count_nonzero(values <= observed + gamma) / values.size
    p_greater = np.count_nonzero(values >= observed - gamma) / values.size
    if alternative == "greater":
        return p_greater
    return min(1.0, 2.0 * min(p_less, p_greater))


def test_paired_null_uses_within_case_swaps() -> None:
    labels = np.array([0, 0, 1, 1])
    candidate = np.array([0.1, 0.2, 0.7, 0.9])
    reference = np.array([0.8, 0.4, 0.6, 0.3])

    auroc = ss.auroc_difference(
        labels=labels,
        candidate=candidate,
        reference=reference,
        method="permutation",
        seed=0,
        n_permutations=100,
    )
    assert auroc.pvalue == pytest.approx(
        _manual_pvalue(ss.auroc_difference, labels, candidate, reference, "two-sided")
    )

    venk = ss.roc_curve_difference(
        labels=labels,
        candidate=candidate,
        reference=reference,
        seed=0,
        n_permutations=100,
    )
    assert venk.pvalue == pytest.approx(
        _manual_pvalue(ss.roc_curve_difference, labels, candidate, reference, "greater")
    )
