from __future__ import annotations

import inspect
from typing import cast

import numpy as np
import pytest

import samesame as ss


def test_public_api_and_signatures() -> None:
    assert set(ss.__all__) == {
        "domain_weights",
        "ess",
        "harm_pvalue",
        "shift_pvalue",
    }
    kw = inspect.Parameter.KEYWORD_ONLY
    pos = inspect.Parameter.POSITIONAL_OR_KEYWORD
    for fn in (ss.shift_pvalue, ss.harm_pvalue):
        assert [
            (p.name, p.kind) for p in inspect.signature(fn).parameters.values()
        ] == [
            ("source", pos),
            ("target", pos),
            ("n_resamples", kw),
            ("rng", kw),
            ("weights", kw),
        ]
    assert [
        (p.name, p.kind)
        for p in inspect.signature(ss.domain_weights).parameters.values()
    ] == [
        ("source", pos),
        ("target", pos),
        ("reweight", kw),
        ("shrinkage", kw),
    ]
    assert [
        (p.name, p.kind) for p in inspect.signature(ss.ess).parameters.values()
    ] == [("weights", pos)]


def test_shift_and_harm_behavior_and_weights() -> None:
    rng = np.random.default_rng(321_654)
    source = rng.normal(0.0, 1.0, size=300)
    target = rng.normal(0.35, 1.0, size=300)
    for fn in (ss.shift_pvalue, ss.harm_pvalue):
        p = fn(source, target, rng=42, n_resamples=16)
        assert isinstance(p, float) and 0.0 < p <= 1.0
        assert p == fn(source, target, rng=np.random.default_rng(42), n_resamples=16)

    conf_src = rng.normal(0.8, 0.08, size=250)
    conf_tgt = rng.normal(0.55, 0.08, size=250)
    assert ss.harm_pvalue(-conf_src, -conf_tgt, n_resamples=64, rng=42) < 0.05
    assert ss.harm_pvalue(conf_src, conf_tgt, n_resamples=64, rng=42) == 1.0
    assert ss.harm_pvalue(-conf_tgt, -conf_src, n_resamples=16, rng=42) == 1.0

    # Exact enumeration over all 6 permutations of 2 source vs 2 target scores
    sep_src, sep_tgt = np.array([0.1, 0.2]), np.array([0.8, 0.9])
    assert ss.shift_pvalue(sep_src, sep_tgt, n_resamples=100) == pytest.approx(2 / 6)
    assert ss.harm_pvalue(sep_src, sep_tgt, n_resamples=100) == pytest.approx(1 / 6)

    overlap_src, overlap_tgt = np.array([0.1, 0.7]), np.array([0.3, 0.9])
    interior_weights = (np.array([0.2, 1.8]), np.array([1.8, 0.2]))
    assert ss.harm_pvalue(overlap_src, overlap_tgt, n_resamples=100) == pytest.approx(
        3 / 6
    )
    assert ss.harm_pvalue(
        overlap_src, overlap_tgt, n_resamples=100, weights=interior_weights
    ) == pytest.approx(5 / 6)

    s_grid = np.linspace(0.0, 1.0, 30)
    t_grid = np.linspace(0.15, 1.15, 30)
    uniform = (np.ones(30), np.ones(30))
    skewed = ss.domain_weights(
        np.linspace(0.05, 0.95, 30),
        np.linspace(0.05, 0.95, 30),
        shrinkage=0.0,
    )
    base_shift = ss.shift_pvalue(s_grid, t_grid, n_resamples=64, rng=42)
    assert base_shift == ss.shift_pvalue(
        s_grid, t_grid, n_resamples=64, rng=42, weights=uniform
    )
    assert base_shift != ss.shift_pvalue(
        s_grid, t_grid, n_resamples=64, rng=42, weights=skewed
    )

    base_harm = ss.harm_pvalue(s_grid, t_grid, n_resamples=64, rng=42)
    assert base_harm == ss.harm_pvalue(
        s_grid, t_grid, n_resamples=64, rng=42, weights=uniform
    )
    assert base_harm < ss.harm_pvalue(
        s_grid, t_grid, n_resamples=64, rng=42, weights=skewed
    )


def test_domain_weights_and_ess() -> None:
    probs = (np.array([0.25, 0.4]), np.array([0.6, 0.75]))
    w_src, w_tgt = ss.domain_weights(*probs, reweight="source")
    assert np.allclose(w_src, [10 / 13, 16 / 13]) and np.allclose(w_tgt, [1.0, 1.0])

    w_src, w_tgt = ss.domain_weights(*probs, reweight="target")
    assert np.allclose(w_src, [1.0, 1.0]) and np.allclose(w_tgt, [16 / 13, 10 / 13])

    w_src, w_tgt = ss.domain_weights(*probs)
    assert np.allclose(w_src, [10 / 13, 16 / 13])
    assert np.allclose(w_tgt, [16 / 13, 10 / 13])
    assert np.allclose([ss.ess(w_src), ss.ess(w_tgt)], (1.8989, 1.8989), atol=1e-4)

    assert np.allclose(ss.domain_weights(*probs, shrinkage=1.0)[0], [1.0, 1.0])
    assert np.allclose(ss.domain_weights(*probs, shrinkage=0.0)[0], [2 / 3, 4 / 3])

    unequal_src, unequal_tgt = ss.domain_weights(
        np.array([0.4, 0.5, 0.6]),
        np.array([0.7]),
        reweight="source",
        shrinkage=0.0,
    )
    assert np.allclose(unequal_src, np.array([2.0, 3.0, 4.5]) * (3 / 9.5))
    assert np.isclose(unequal_tgt[0], 1.0)

    bounded = ss.domain_weights(np.array([0.0, 0.5]), np.array([0.5, 1.0]))
    assert np.allclose([ss.ess(w) for w in bounded], (1.0, 1.0), atol=1e-4)
    assert ss.ess(np.array([2.0, 2.0])) == pytest.approx(2.0)


def test_invalid_inputs() -> None:
    source, target = np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5])
    for fn in (ss.shift_pvalue, ss.harm_pvalue):
        for w in (
            (np.ones(2), np.ones(2)),
            (np.ones(3), np.ones(1)),
            (np.zeros(3), np.ones(2)),
            (np.array([-1.0, 1.0, 1.0]), np.ones(2)),
            (np.array([np.nan, 1.0, 1.0]), np.ones(2)),
        ):
            with pytest.raises(ValueError, match="weights"):
                fn(source, target, weights=w)
        for bad_n in (0, -1, 99.5):
            with pytest.raises(ValueError, match="n_resamples"):
                fn(source, target, n_resamples=cast(int, bad_n))
        for bad_source in (np.array([0.1, np.nan, 0.3]), np.array([]), np.ones((2, 1))):
            with pytest.raises(ValueError, match="non-empty finite 1-D arrays"):
                fn(source=bad_source, target=target)

    for bad_w in (
        np.array([]),
        np.zeros(2),
        np.array([-1.0, 2.0]),
        np.array([np.nan, 1.0]),
        np.ones((2, 1)),
    ):
        with pytest.raises(ValueError, match="weights"):
            ss.ess(bad_w)

    valid = np.array([0.5, 0.5])
    for bad_prob in (
        np.array([-0.1, 0.5]),
        np.array([0.5, 1.1]),
        np.array([0.5, np.nan]),
        np.array([0.5, np.inf]),
        np.ones((2, 2)) * 0.5,
        np.array([]),
    ):
        with pytest.raises(ValueError, match="non-empty 1-D arrays in"):
            ss.domain_weights(bad_prob, valid)
    for bad_shrinkage in (-0.1, 1.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="shrinkage in"):
            ss.domain_weights(valid, valid, shrinkage=bad_shrinkage)
    with pytest.raises(ValueError, match="reweight in"):
        ss.domain_weights(valid, valid, reweight="not-a-mode")  # type: ignore
