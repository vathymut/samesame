from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    PAIRED_HOLDERS,
    assert_permutation_option_guards,
    bad_scores,
    good_scores,
    labels_array,
    model_scores,
    tiny_paired,
)
from sklearn.metrics import roc_auc_score

import samesame as ss


def test_delong_agrees_with_sklearn() -> None:
    labels, s1, s2 = model_scores(size=60)
    # Ensure both classes exist for the fixed seed path.
    labels[:2] = [0, 1]
    s1[::15] = 0.5
    s2[::20] = 0.5
    a1, a2 = roc_auc_score(labels, s1), roc_auc_score(labels, s2)
    assert 0.0 < a1 < 1.0 and 0.0 < a2 < 1.0 and a1 != a2
    test = ss.DeLong(labels, s1, s2)
    r = test.asymptotic()
    assert isinstance(r, ss.TestResult)
    assert r.test_name == "DeLong (asymptotic)"
    assert r.statistic == pytest.approx(a1 - a2)
    assert r.alternative == "two-sided"
    assert 0.0 <= r.pvalue <= 1.0


def test_delong_tails_and_degenerate() -> None:
    labels = labels_array()
    good = good_scores()
    bad = bad_scores()
    a_good, a_bad = roc_auc_score(labels, good), roc_auc_score(labels, bad)
    r = ss.DeLong(labels, good, bad).asymptotic()
    assert 0.0 <= r.pvalue <= 1.0
    assert r.statistic == pytest.approx(a_good - a_bad)
    assert ss.DeLong(labels, bad, good).asymptotic().statistic == pytest.approx(
        -r.statistic
    )
    assert ss.DeLong(labels, good, good).asymptotic().pvalue == 1.0
    assert ss.DeLong(labels, np.ones(6), np.ones(6)).asymptotic().pvalue == 1.0
    assert ss.DeLong(labels, good, np.full(6, 0.5)).asymptotic().pvalue == 0.0
    r_greater = ss.DeLong(labels, good, bad).asymptotic(alternative="greater")
    r_less = ss.DeLong(labels, good, bad).asymptotic(alternative="less")
    assert r_greater.pvalue == pytest.approx(r.pvalue / 2)
    assert r_greater.pvalue + r_less.pvalue == pytest.approx(1.0)
    assert ss.DeLong(labels, good, bad).asymptotic() == r
    assert ss.DeLong(labels, good, bad).asymptotic(alternative="greater") == r_greater


def test_delong_permutation() -> None:
    labels, s1, s2 = model_scores()
    a1, a2 = roc_auc_score(labels, s1), roc_auc_score(labels, s2)
    test = ss.DeLong(labels, s1, s2)
    r = test.permutation(seed=42, n_permutations=64)
    assert isinstance(r, ss.TestResult)
    assert r.test_name == "DeLong (permutation)"
    assert r.alternative == "two-sided"
    assert r.statistic == pytest.approx(a1 - a2)
    assert r.statistic == pytest.approx(
        ss.DeLong(labels, s1, s2).asymptotic().statistic
    )
    assert 0.0 < r.pvalue <= 1.0
    # Deterministic by default (seed=0); explicit seeds still work.
    assert ss.DeLong(labels, s1, s2).permutation(n_permutations=64) == ss.DeLong(
        labels, s1, s2
    ).permutation(seed=0, n_permutations=64)
    # Deterministic given the same seed.
    assert ss.DeLong(labels, s1, s2).permutation(seed=42, n_permutations=64) == r
    r43 = ss.DeLong(labels, s1, s2).permutation(seed=43, n_permutations=64)
    assert r.statistic == r43.statistic
    # Batching does not change the result.
    batched = ss.DeLong(labels, s1, s2).permutation(
        seed=42, n_permutations=64, batch=16
    )
    assert batched == r
    # Swapping inputs negates the statistic.
    swapped = ss.DeLong(labels, s2, s1).permutation(seed=42, n_permutations=64)
    assert swapped.statistic == pytest.approx(-r.statistic)
    assert ss.DeLong(labels, s2, s1).permutation(
        alternative="greater", seed=42, n_permutations=64
    ).pvalue == pytest.approx(
        ss.DeLong(labels, s1, s2)
        .permutation(alternative="less", seed=42, n_permutations=64)
        .pvalue
    )
    # Identical scorers tie with p == 1.
    tie = ss.DeLong(labels, s1, s1).permutation(seed=42, n_permutations=32)
    assert tie.statistic == pytest.approx(0.0)
    assert tie.pvalue == 1.0


def test_venkatraman_permutation() -> None:
    labels, s1, s2 = model_scores()
    r = ss.Venkatraman(labels, s1, s2).permutation(seed=42, n_permutations=64)
    assert isinstance(r, ss.TestResult)
    assert r.test_name == "Venkatraman (permutation)"
    assert r.alternative == "greater"
    assert r.statistic >= 0.0
    assert 0.0 < r.pvalue <= 1.0
    # Deterministic given the same seed.
    assert ss.Venkatraman(labels, s1, s2).permutation(seed=42, n_permutations=64) == r
    other = ss.Venkatraman(labels, s1, s2).permutation(seed=43, n_permutations=64)
    assert other.statistic == pytest.approx(r.statistic)
    # Batching does not change the result.
    batched = ss.Venkatraman(labels, s1, s2).permutation(
        seed=42, n_permutations=64, batch=16
    )
    assert batched == r
    # Symmetric: swapping scorers keeps the statistic.
    swapped = ss.Venkatraman(labels, s2, s1).permutation(seed=42, n_permutations=64)
    assert swapped.statistic == pytest.approx(r.statistic)
    # Identical scorers tie with p == 1.
    tie = ss.Venkatraman(labels, s1, s1).permutation(seed=42, n_permutations=32)
    assert tie.statistic == pytest.approx(0.0)
    assert tie.pvalue == 1.0
    # Crossing curves with near-equal AUCs: DeLong sees no gap, Venkatraman does.
    ctrl = np.linspace(0.0, 1.0, 30)
    cross_cand = np.concatenate([ctrl, np.array([0.99] * 15 + [0.35] * 15)])
    cross_ref = np.concatenate([ctrl, np.full(30, 0.65)])
    labels_cross = np.array([0] * 30 + [1] * 30)
    assert ss.DeLong(labels_cross, cross_cand, cross_ref).asymptotic().pvalue > 0.5
    assert (
        ss.DeLong(labels_cross, cross_cand, cross_ref)
        .permutation(seed=0, n_permutations=256)
        .pvalue
        > 0.2
    )
    cross = ss.Venkatraman(labels_cross, cross_cand, cross_ref).permutation(
        seed=0, n_permutations=256
    )
    assert cross.statistic == pytest.approx(765.0)
    assert cross.pvalue < 0.05


@pytest.mark.parametrize("cls", PAIRED_HOLDERS)
def test_invalid_inputs_paired(cls: type) -> None:
    labels, good, bad = tiny_paired()
    # Binary labels with both classes and matching finite scores.
    with pytest.raises(ValueError):
        cls(np.array([0, 2, 1]), good, good)
    with pytest.raises(ValueError):
        cls(np.array([1, 1, 1]), good, good)
    with pytest.raises(ValueError):
        cls(labels, np.array([0.1, 0.2]), good)
    with pytest.raises(ValueError):
        cls(labels, good, np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        cls(labels, good, np.array([0.1, np.nan, 0.3]))
    with pytest.raises(TypeError):
        cls(labels, {"a": 1}, good)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cls([[0], [1, 1]], good, good)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cls(np.array([[0, 1], [0, 1]]), good, good)
    with pytest.raises(ValueError, match="both classes"):
        cls(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError, match="must not be empty"):
        cls(labels, np.array([]), good)
    with pytest.raises(ValueError, match="must not be empty"):
        cls(labels, good, np.array([]))
    with pytest.raises(ValueError):
        cls(labels, "abc", good)  # type: ignore[arg-type]
    # Constructors accept data only.
    with pytest.raises(TypeError):
        cls(labels, good, bad, seed=42)  # type: ignore[call-arg]
    # Permutation options are validated on run.
    holder = cls(labels, good, bad)
    assert_permutation_option_guards(holder)


def test_invalid_inputs_delong_options() -> None:
    labels, good, bad = tiny_paired()
    three = ss.DeLong(labels, good, bad)
    with pytest.raises(ValueError):
        three.asymptotic(alternative="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        three.asymptotic(alternative=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        three.permutation(alternative="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        three.permutation(alternative=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        three.asymptotic(seed=42)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        three.permutation(alternative="greater", method=object())  # type: ignore[call-arg]
    configured = three.permutation(seed=42, n_permutations=16)
    assert isinstance(configured, ss.TestResult)
    assert configured.test_name == "DeLong (permutation)"


def test_venkatraman_fixed_direction() -> None:
    labels, candidate, reference = tiny_paired()
    holder = ss.Venkatraman(labels, candidate, reference)
    assert holder.permutation(n_permutations=16).alternative == "greater"
    with pytest.raises(TypeError):
        holder.permutation(alternative="greater")  # type: ignore[call-arg]


def _manual_pvalue(
    test_type: type,
    labels: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    alternative: str,
) -> float:
    """Return the exact p-value from all within-case swaps."""
    values = []
    for mask in np.ndindex(*(2,) * labels.size):
        swap = np.array(mask, dtype=bool)
        c = np.where(swap, reference, candidate)
        r = np.where(swap, candidate, reference)
        values.append(test_type(labels, c, r).statistic)
    values = np.asarray(values)
    observed = test_type(labels, candidate, reference).statistic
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

    delong = ss.DeLong(labels, candidate, reference).permutation(
        seed=0, n_permutations=100
    )
    assert delong.pvalue == pytest.approx(
        _manual_pvalue(ss.DeLong, labels, candidate, reference, "two-sided")
    )

    venk = ss.Venkatraman(labels, candidate, reference).permutation(
        seed=0, n_permutations=100
    )
    assert venk.pvalue == pytest.approx(
        _manual_pvalue(ss.Venkatraman, labels, candidate, reference, "greater")
    )
