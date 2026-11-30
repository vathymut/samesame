from __future__ import annotations

import inspect
from dataclasses import fields

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import samesame as ss


def _labels() -> np.ndarray:
    return np.array([0, 0, 0, 1, 1, 1])


def _good_scores() -> np.ndarray:
    return np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])


def _bad_scores() -> np.ndarray:
    return np.array([0.4, 0.5, 0.6, 0.5, 0.6, 0.7])


def _tiny_pair() -> tuple[np.ndarray, np.ndarray]:
    """Return a tiny source and target pair."""
    return np.array([0.1, 0.2]), np.array([0.4, 0.5])


def _assert_permutation_signature(fn: object) -> None:
    """Check the shared set_permutation contract."""
    pos = inspect.Parameter.POSITIONAL_OR_KEYWORD
    sig = inspect.signature(fn)  # type: ignore[arg-type]
    assert [(p.name, p.kind) for p in sig.parameters.values()] == [
        ("self", pos),
        ("seed", pos),
        ("n_permutations", pos),
        ("batch", pos),
    ]
    assert sig.parameters["seed"].default is None
    assert sig.parameters["n_permutations"].default == 9999
    assert sig.parameters["batch"].default is None


def _assert_null(result: ss.TestResult, size: int) -> np.ndarray:
    """Check the read-only null contract and return it."""
    null = result.extra["null"]
    assert isinstance(null, np.ndarray) and null.shape == (size,)
    assert null.dtype == float
    assert not null.flags.writeable
    return null


def _assert_init_signature(fn: object, names: list[str], default: str) -> None:
    """Check the shared holder init contract."""
    pos = inspect.Parameter.POSITIONAL_OR_KEYWORD
    sig = inspect.signature(fn)  # type: ignore[arg-type]
    assert [(p.name, p.kind) for p in sig.parameters.values()] == [
        (name, pos) for name in names
    ]
    assert sig.parameters["inference"].default == default


def test_public_api_and_signatures() -> None:
    assert set(ss.__all__) == {
        "MannWhitneyU",
        "Dsos",
        "DeLong",
        "TestResult",
        "Venkatraman",
    }
    assert not hasattr(ss, "auroc_test")
    assert not hasattr(ss, "PermutationResult")
    assert not hasattr(ss, "AsymptoticResult")
    assert not hasattr(ss, "MannWhitneyPermutation")
    assert not hasattr(ss, "DeLongPermutation")
    pos = inspect.Parameter.POSITIONAL_OR_KEYWORD
    _assert_init_signature(
        ss.MannWhitneyU, ["source", "target", "inference"], "permutation"
    )
    _assert_init_signature(ss.Dsos, ["source", "target", "inference"], "permutation")
    for cls in (ss.MannWhitneyU, ss.Dsos):
        assert [
            (p.name, p.kind)
            for p in list(inspect.signature(cls.overlap).parameters.values())[1:]
        ] == [("p_source", pos), ("p_target", pos), ("shrinkage", pos)]
        assert inspect.signature(cls.overlap).parameters["shrinkage"].default == 0.0
        assert not hasattr(cls, "any_shift")
        assert not hasattr(cls, "tail_shift")
    for cls in (ss.MannWhitneyU, ss.Dsos):
        sig = inspect.signature(cls.__call__)
        assert [(p.name, p.kind) for p in sig.parameters.values()] == [("self", pos)]
        _assert_permutation_signature(cls.set_permutation)
    _assert_init_signature(
        ss.DeLong, ["y_true", "candidate", "reference", "inference"], "asymptotic"
    )
    sig = inspect.signature(ss.DeLong.__call__)
    assert [(p.name, p.kind) for p in sig.parameters.values()] == [
        ("self", pos),
        ("alternative", pos),
    ]
    assert sig.parameters["alternative"].default == "two-sided"
    assert not hasattr(ss.DeLong, "auc_diff")
    _assert_permutation_signature(ss.DeLong.set_permutation)
    _assert_init_signature(
        ss.Venkatraman,
        ["y_true", "candidate", "reference", "inference"],
        "permutation",
    )
    sig = inspect.signature(ss.Venkatraman.__call__)
    assert [(p.name, p.kind) for p in sig.parameters.values()] == [("self", pos)]
    _assert_permutation_signature(ss.Venkatraman.set_permutation)
    assert [f.name for f in fields(ss.TestResult)] == [
        "pvalue",
        "statistic",
        "test_name",
        "alternative",
        "extra",
    ]


def test_call_is_canonical() -> None:
    rng = np.random.default_rng(321_654)
    source = rng.normal(0.0, 1.0, size=300)
    target = rng.normal(0.35, 1.0, size=300)
    mwu = ss.MannWhitneyU(source, target).set_permutation(seed=42, n_permutations=16)
    assert mwu.inference == "permutation"
    assert mwu.ess is None
    with pytest.raises(TypeError):
        ss.MannWhitneyU(source, target, seed=42)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        ss.MannWhitneyU(source, target, inference="bogus")  # type: ignore[arg-type]
    r_call = mwu()
    assert isinstance(r_call, ss.TestResult)
    assert r_call.test_name == "Mann-Whitney U (permutation)"
    assert r_call.extra["n_permutations"] == 16
    assert r_call.alternative == "two-sided"
    assert set(r_call.extra) == {"null", "n_permutations"}
    other = ss.MannWhitneyU(source, target).set_permutation(
        np.random.default_rng(42), 16
    )
    assert r_call == other()
    with pytest.raises(NotImplementedError):
        ss.MannWhitneyU(source, target, inference="asymptotic")()
    with pytest.raises(ValueError):
        ss.MannWhitneyU(source, target, inference="asymptotic").set_permutation(seed=42)

    dsos = ss.Dsos(source, target).set_permutation(seed=42, n_permutations=16)
    assert dsos.inference == "permutation"
    with pytest.raises(TypeError):
        ss.Dsos(source, target, seed=42)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        ss.Dsos(source, target, inference="bogus")  # type: ignore[arg-type]
    r_call = dsos()
    assert r_call.test_name == "D-SOS (permutation)"
    assert r_call.alternative == "greater"
    assert 0.0 < r_call.pvalue <= 1.0
    for r in (r_call, mwu()):
        null = _assert_null(r, 16)
        assert ((null >= 0.0) & (null <= 1.0)).all()
    assert "shape=(16,)" in repr(r_call)
    with pytest.raises(NotImplementedError):
        ss.Dsos(source, target, inference="asymptotic")()
    with pytest.raises(ValueError):
        ss.Dsos(source, target, inference="asymptotic").set_permutation(seed=42)

    conf_src = rng.normal(0.8, 0.08, size=250)
    conf_tgt = rng.normal(0.55, 0.08, size=250)
    assert ss.Dsos(-conf_src, -conf_tgt).set_permutation(42, 64)().pvalue < 0.05
    assert (
        ss.Dsos(conf_src, conf_tgt).set_permutation(seed=42, n_permutations=64)().pvalue
        == 1.0
    )
    assert (
        ss.Dsos(-conf_tgt, -conf_src)
        .set_permutation(seed=42, n_permutations=16)()
        .pvalue
        == 1.0
    )


def test_holder_is_read_only() -> None:
    tiny_src, tiny_tgt = _tiny_pair()
    two = ss.MannWhitneyU(tiny_src, tiny_tgt)
    assert two.inference == "permutation"
    assert not two.source.flags.writeable
    assert not two.target.flags.writeable
    with pytest.raises(AttributeError):
        two.source = np.array([0.0, 0.0])  # type: ignore[assignment]
    with pytest.raises(AttributeError):
        two.inference = "asymptotic"  # type: ignore[assignment]
    configured = two.set_permutation(seed=42, n_permutations=16)
    assert isinstance(configured, ss.MannWhitneyU)
    assert configured.inference == "permutation"
    harm_holder = ss.Dsos(tiny_src, tiny_tgt)
    assert harm_holder.inference == "permutation"
    with pytest.raises(AttributeError):
        harm_holder.inference = "asymptotic"  # type: ignore[assignment]
    configured_harm = harm_holder.set_permutation(seed=42, n_permutations=16)
    assert isinstance(configured_harm, ss.Dsos)
    for inference in ("asymptotic", "permutation"):
        paired = ss.DeLong(_labels(), _good_scores(), _bad_scores(), inference)
        assert paired.inference == inference
        assert not paired.y_true.flags.writeable
        assert not paired.candidate.flags.writeable
        assert not paired.reference.flags.writeable
        with pytest.raises(AttributeError):
            paired.inference = "asymptotic"  # type: ignore[assignment]
    venk = ss.Venkatraman(_labels(), _good_scores(), _bad_scores())
    assert venk.inference == "permutation"
    assert not venk.y_true.flags.writeable
    assert not venk.candidate.flags.writeable
    assert not venk.reference.flags.writeable
    with pytest.raises(AttributeError):
        venk.y_true = np.array([0, 0, 0, 1, 1, 1])  # type: ignore[assignment]
    with pytest.raises(AttributeError):
        venk.inference = "asymptotic"  # type: ignore[assignment]


def test_exact_enumeration() -> None:
    # Exact enumeration over all 6 permutations of 2 source vs 2 target scores
    sep_src, sep_tgt = np.array([0.1, 0.2]), np.array([0.8, 0.9])
    r = ss.MannWhitneyU(sep_src, sep_tgt).set_permutation(n_permutations=100)()
    assert r.pvalue == pytest.approx(2 / 6) and r.statistic == pytest.approx(1.0)
    assert any(v == pytest.approx(1.0) for v in r.extra["null"])
    r = ss.Dsos(sep_src, sep_tgt).set_permutation(n_permutations=100)()
    assert r.pvalue == pytest.approx(1 / 6) and 0.0 < r.statistic <= 1.0
    assert any(v == pytest.approx(r.statistic) for v in r.extra["null"])

    overlap_src, overlap_tgt = np.array([0.1, 0.7]), np.array([0.3, 0.9])
    # Full-grid tail integral (drop_intermediate=False): 2 of 6 labelings
    # score >= observed.
    assert ss.Dsos(overlap_src, overlap_tgt).set_permutation(
        n_permutations=100
    )().pvalue == pytest.approx(2 / 6)


def test_overlap() -> None:
    overlap_src, overlap_tgt = np.array([0.1, 0.7]), np.array([0.3, 0.9])
    # Overlap-only weighting: p's chosen so density ratios equal the
    # interior weights [0.2, 1.8] / [1.8, 0.2] (down-weight separated pair).
    p_src = np.array([0.2 / 1.2, 1.8 / 2.8])
    p_tgt = np.array([1.0 / 2.8, 1.0 / 1.2])
    for cls in (ss.MannWhitneyU, ss.Dsos):
        two = cls(overlap_src, overlap_tgt)
        assert two.ess is None
        weighted = two.overlap(p_src, p_tgt)
        assert isinstance(weighted, cls)
        assert weighted.ess is not None
    assert ss.Dsos(overlap_src, overlap_tgt).overlap(p_src, p_tgt).set_permutation(
        n_permutations=100
    )().pvalue == pytest.approx(5 / 6)

    s_grid = np.linspace(0.0, 1.0, 30)
    t_grid = np.linspace(0.15, 1.15, 30)
    two = ss.MannWhitneyU(s_grid, t_grid)
    uniform = two.overlap(np.full(30, 0.5), np.full(30, 0.5), 1.0)
    assert uniform.ess is not None
    assert uniform.inference == "permutation"
    skewed = two.overlap(np.linspace(0.05, 0.95, 30), np.linspace(0.05, 0.95, 30))
    base_shift = two.set_permutation(seed=42, n_permutations=64)()
    assert base_shift == uniform.set_permutation(seed=42, n_permutations=64)()
    assert base_shift != skewed.set_permutation(seed=42, n_permutations=64)()

    harm = ss.Dsos(s_grid, t_grid)
    base_harm = harm.set_permutation(seed=42, n_permutations=64)()
    assert (
        base_harm
        == harm.overlap(np.full(30, 0.5), np.full(30, 0.5), 1.0).set_permutation(
            seed=42, n_permutations=64
        )()
    )
    assert (
        base_harm.pvalue
        < harm.overlap(np.linspace(0.05, 0.95, 30), np.linspace(0.05, 0.95, 30))
        .set_permutation(seed=42, n_permutations=64)()
        .pvalue
    )

    # ESS math travels with the weighted copy; shrinkage blends toward uniform.
    p_source, p_target = np.array([0.25, 0.4]), np.array([0.6, 0.75])
    tiny_src, tiny_tgt = _tiny_pair()
    ess_two = ss.MannWhitneyU(tiny_src, tiny_tgt)
    w = ess_two.overlap(p_source, p_target)
    assert isinstance(w, ss.MannWhitneyU)
    assert w.ess == pytest.approx((1.8, 1.8))
    w_half = ess_two.overlap(p_source, p_target, 0.5)
    assert w_half.ess == pytest.approx((1.8989, 1.8989), abs=1e-4)
    bounded = ess_two.overlap(np.array([0.0, 0.5]), np.array([0.5, 1.0]))
    assert bounded.ess == pytest.approx((1.0, 1.0), abs=1e-4)
    d = ss.Dsos(tiny_src, tiny_tgt).overlap(p_source, p_target)
    assert isinstance(d, ss.Dsos) and d.ess == pytest.approx((1.8, 1.8))


def test_invalid_inputs() -> None:
    target = np.array([0.4, 0.5])
    # Fail fast at construction: 2-D, NaN, and empty inputs never reach a test.
    with pytest.raises(ValueError):
        ss.MannWhitneyU(np.ones((2, 1)), target)
    with pytest.raises(ValueError):
        ss.Dsos(np.array([0.1, np.nan, 0.3]), target)
    with pytest.raises(ValueError):
        ss.MannWhitneyU(np.array([]), target)
    with pytest.raises(ValueError):
        ss.MannWhitneyU(target, target, inference="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ss.Dsos(target, target, inference="bogus")  # type: ignore[arg-type]
    # Config lives on the holder, not the call.
    with pytest.raises(TypeError):
        ss.MannWhitneyU(target, target, seed=42)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ss.Dsos(target, target, seed=42)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ss.Dsos(target, target, n_permutations=10)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        ss.MannWhitneyU(np.array([0.1, 0.2]), target).set_permutation(n_permutations=0)
    with pytest.raises(ValueError):
        ss.MannWhitneyU(np.array([0.1, 0.2]), target).set_permutation(n_permutations=-5)
    with pytest.raises(ValueError):
        ss.Dsos(np.array([0.1, 0.2]), target).set_permutation(n_permutations=0)
    with pytest.raises(ValueError):
        ss.Dsos(np.array([0.1, 0.2]), target).set_permutation(n_permutations=-5)
    with pytest.raises(NotImplementedError):
        ss.MannWhitneyU(np.array([0.1, 0.2]), target, inference="asymptotic")()
    with pytest.raises(ValueError):
        ss.MannWhitneyU(
            np.array([0.1, 0.2]), target, inference="asymptotic"
        ).set_permutation(seed=42)
    with pytest.raises(NotImplementedError):
        ss.Dsos(np.array([0.1, 0.2]), target, inference="asymptotic")()
    with pytest.raises(ValueError):
        ss.Dsos(np.array([0.1, 0.2]), target, inference="asymptotic").set_permutation(
            seed=42
        )
    # Overlap probabilities must match the samples; shrinkage stays in [0, 1].
    two = ss.MannWhitneyU(np.array([0.1, 0.2]), target)
    with pytest.raises(ValueError):
        two.overlap(np.array([0.5]), np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        two.overlap(np.array([0.5, 0.5]), np.array([0.5]))
    with pytest.raises(ValueError):
        two.overlap(np.array([0.5, 0.5]), np.array([0.5, 0.5]), 1.5)
    # Paired inputs: binary labels with both classes, matching finite scores.
    good = np.array([0.1, 0.2, 0.3])
    for inference in ("asymptotic", "permutation"):
        with pytest.raises(ValueError):
            ss.DeLong(np.array([0, 2, 1]), good, good, inference)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ss.DeLong(np.array([1, 1, 1]), good, good, inference)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ss.DeLong(np.array([0, 0, 1]), np.array([0.1, 0.2]), good, inference)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ss.DeLong(np.array([0, 0, 1]), good, np.array([0.1, 0.2]), inference)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ss.DeLong(
                np.array([0, 0, 1]), good, np.array([0.1, np.nan, 0.3]), inference
            )  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ss.DeLong(np.array([0, 0, 1]), good, good, inference="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ss.DeLong(np.array([0, 0, 1]), {"a": 1}, good)  # type: ignore[arg-type]
    # Uncoercible, non-1D, and empty inputs fail fast too.
    garbage = "abc"
    ragged = [[0], [1, 1]]
    with pytest.raises(ValueError):
        ss.MannWhitneyU(garbage, target)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ss.DeLong(ragged, good, good)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ss.DeLong(np.array([[0, 1], [0, 1]]), good, good)
    with pytest.raises(ValueError):
        ss.DeLong(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError):
        ss.DeLong(np.array([0, 0, 1]), garbage, good)  # type: ignore[arg-type]
    good3 = np.array([0.1, 0.2, 0.3])
    bad3 = np.array([0.3, 0.2, 0.1])
    three = ss.DeLong(np.array([0, 0, 1]), good3, bad3)
    with pytest.raises(ValueError):
        three("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        three.set_permutation(seed=42)
    three_perm = ss.DeLong(np.array([0, 0, 1]), good3, bad3, inference="permutation")
    with pytest.raises(ValueError):
        three_perm("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        three_perm.set_permutation(n_permutations=0)
    with pytest.raises(ValueError):
        three_perm.set_permutation(seed=42, n_permutations=-5)
    with pytest.raises(TypeError):
        ss.DeLong(np.array([0, 0, 1]), good3, bad3, seed=42)  # type: ignore[call-arg]
    configured = three_perm.set_permutation(seed=42, n_permutations=16)
    assert isinstance(configured, ss.DeLong)
    assert configured.inference == "permutation"
    # Venkatraman shares the paired validation; config lives on the holder.
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([[0, 1], [0, 1]]), good3, good3)
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 2, 1]), good3, bad3)
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([1, 1, 1]), good3, bad3)
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 0, 1]), np.array([0.1, 0.2]), good3)
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, np.array([0.1, np.nan, 0.3]))
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, bad3, inference="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, bad3, seed=42)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, bad3).set_permutation(
            n_permutations=0
        )
    with pytest.raises(ValueError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, bad3).set_permutation(
            n_permutations=-5
        )
    with pytest.raises(NotImplementedError):
        ss.Venkatraman(np.array([0, 0, 1]), good3, bad3, inference="asymptotic")()
    with pytest.raises(ValueError):
        ss.Venkatraman(
            np.array([0, 0, 1]), good3, bad3, inference="asymptotic"
        ).set_permutation(seed=42)


def test_delong_agrees_with_sklearn() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=60)
    y_true[:2] = [0, 1]
    s1 = rng.normal(size=60)
    s2 = rng.normal(size=60)
    s1[::15] = 0.5
    s2[::20] = 0.5
    a1, a2 = roc_auc_score(y_true, s1), roc_auc_score(y_true, s2)
    assert 0.0 < a1 < 1.0 and 0.0 < a2 < 1.0 and a1 != a2
    test = ss.DeLong(y_true, s1, s2)
    r = test()
    assert isinstance(r, ss.TestResult)
    assert r.test_name == "DeLong (asymptotic)"
    assert r.statistic == pytest.approx(a1 - a2)
    assert r.extra["auroc"] == pytest.approx({"candidate": a1, "reference": a2})
    assert r.extra["se"] > 0.0
    assert r.alternative == "two-sided"
    assert "null" not in repr(r)
    assert 0.0 <= r.pvalue <= 1.0


def test_delong_tails_and_degenerate() -> None:
    y_true = _labels()
    good = _good_scores()
    bad = _bad_scores()
    r = ss.DeLong(y_true, good, bad)()
    assert 0.0 <= r.pvalue <= 1.0
    assert r.extra["auroc"] == pytest.approx(
        {"candidate": 1.0, "reference": r.extra["auroc"]["reference"]}
    )
    assert r.statistic == pytest.approx(
        r.extra["auroc"]["candidate"] - r.extra["auroc"]["reference"]
    )
    assert ss.DeLong(y_true, bad, good)().statistic == pytest.approx(-r.statistic)
    assert ss.DeLong(y_true, good, good)().pvalue == 1.0
    assert ss.DeLong(y_true, np.ones(6), np.ones(6))().pvalue == 1.0
    assert ss.DeLong(y_true, good, np.full(6, 0.5))().pvalue == 0.0
    r_greater = ss.DeLong(y_true, good, bad)("greater")
    r_less = ss.DeLong(y_true, good, bad)("less")
    assert r_greater.pvalue == pytest.approx(r.pvalue / 2)
    assert r_greater.pvalue + r_less.pvalue == pytest.approx(1.0)


def test_delong_permutation() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=60)
    y_true[:2] = [0, 1]
    s1 = rng.normal(size=60)
    s2 = rng.normal(size=60)
    a1, a2 = roc_auc_score(y_true, s1), roc_auc_score(y_true, s2)
    test = ss.DeLong(y_true, s1, s2, inference="permutation").set_permutation(
        seed=42, n_permutations=64
    )
    r = test()
    assert isinstance(r, ss.TestResult)
    assert r.test_name == "DeLong (permutation)"
    assert r.alternative == "two-sided"
    assert r.statistic == pytest.approx(a1 - a2)
    assert r.statistic == pytest.approx(ss.DeLong(y_true, s1, s2)().statistic)
    assert r.extra["auroc"] == pytest.approx({"candidate": a1, "reference": a2})
    assert r.extra["n_permutations"] == 64
    assert set(r.extra) == {"null", "n_permutations", "auroc"}
    null = _assert_null(r, 64)
    assert "shape=(64,)" in repr(r)
    assert 0.0 < r.pvalue <= 1.0
    # Deterministic given the same seed.
    other = ss.DeLong(y_true, s1, s2, inference="permutation").set_permutation(
        seed=42, n_permutations=64
    )
    assert test() == other()
    r43 = ss.DeLong(y_true, s1, s2, inference="permutation").set_permutation(
        seed=43, n_permutations=64
    )()
    # p-values are quantized so different seeds can tie; the null must differ.
    assert r.statistic == r43.statistic
    assert not np.array_equal(r.extra["null"], r43.extra["null"])
    # batch is passed through to scipy.stats.permutation_test.
    batched = ss.DeLong(y_true, s1, s2, inference="permutation").set_permutation(
        seed=42, n_permutations=64, batch=16
    )()
    assert batched.extra["null"].shape == (64,)
    assert batched.statistic == r.statistic
    # Swapping inputs negates the statistic and mirrors the null.
    swapped_test = ss.DeLong(y_true, s2, s1, inference="permutation").set_permutation(
        seed=42, n_permutations=64
    )
    swapped = swapped_test()
    assert swapped.statistic == pytest.approx(-r.statistic)
    assert swapped.extra["null"] == pytest.approx(-null)
    assert swapped_test("greater").pvalue == pytest.approx(
        ss.DeLong(y_true, s1, s2, inference="permutation")
        .set_permutation(seed=42, n_permutations=64)("less")
        .pvalue
    )
    # Identical scorers tie with p == 1.
    tie = ss.DeLong(y_true, s1, s1, inference="permutation").set_permutation(
        seed=42, n_permutations=32
    )()
    assert tie.statistic == pytest.approx(0.0)
    assert tie.pvalue == 1.0
    assert (tie.extra["null"] == 0.0).all()


def test_mannwhitneyu_permutation() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=60)
    s1 = rng.normal(size=60)
    a1 = roc_auc_score(y_true, s1)
    test = ss.MannWhitneyU(
        s1[y_true == 0], s1[y_true == 1], inference="permutation"
    ).set_permutation(seed=42, n_permutations=64)
    r = test()
    assert r.test_name == "Mann-Whitney U (permutation)"
    assert r.statistic == pytest.approx(a1)
    assert set(r.extra) == {"null", "n_permutations"}
    # batch is passed through to scipy.stats.permutation_test.
    batched = ss.MannWhitneyU(
        s1[y_true == 0], s1[y_true == 1], inference="permutation"
    ).set_permutation(seed=42, n_permutations=64, batch=16)()
    assert batched.extra["null"].shape == (64,)
    assert batched.statistic == pytest.approx(a1)
    assert ss.Dsos(s1[y_true == 0], s1[y_true == 1]).set_permutation(
        seed=42, n_permutations=64, batch=16
    )().extra["null"].shape == (64,)
    # Asymptotic path is intentionally unimplemented.
    with pytest.raises(NotImplementedError):
        ss.MannWhitneyU(s1[y_true == 0], s1[y_true == 1], inference="asymptotic")()
    with pytest.raises(NotImplementedError):
        ss.Dsos(s1[y_true == 0], s1[y_true == 1], inference="asymptotic")()


def test_venkatraman_permutation() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=60)
    y_true[:2] = [0, 1]
    s1 = rng.normal(size=60)
    s2 = rng.normal(size=60)
    a1, a2 = roc_auc_score(y_true, s1), roc_auc_score(y_true, s2)
    r = ss.Venkatraman(y_true, s1, s2).set_permutation(seed=42, n_permutations=64)()
    assert isinstance(r, ss.TestResult)
    assert r.test_name == "Venkatraman (permutation)"
    assert r.alternative == "two-sided"
    assert r.statistic >= 0.0
    assert r.extra["auroc"] == pytest.approx({"candidate": a1, "reference": a2})
    assert r.extra["n_permutations"] == 64
    assert set(r.extra) == {"null", "n_permutations", "auroc"}
    null = _assert_null(r, 64)
    assert (null >= 0.0).all()
    assert 0.0 < r.pvalue <= 1.0
    assert "shape=(64,)" in repr(r)
    # Deterministic given the same seed; null differs across seeds.
    assert (
        ss.Venkatraman(y_true, s1, s2).set_permutation(seed=42, n_permutations=64)()
        == r
    )
    other = ss.Venkatraman(y_true, s1, s2).set_permutation(seed=43, n_permutations=64)()
    assert other.statistic == pytest.approx(r.statistic)
    assert not np.array_equal(other.extra["null"], null)
    # batch is passed through to scipy.stats.permutation_test.
    batched = ss.Venkatraman(y_true, s1, s2).set_permutation(
        seed=42, n_permutations=64, batch=16
    )()
    assert batched.extra["null"].shape == (64,)
    assert batched.statistic == pytest.approx(r.statistic)
    # Symmetric: swapping scorers keeps the statistic and null.
    swapped = ss.Venkatraman(y_true, s2, s1).set_permutation(
        seed=42, n_permutations=64
    )()
    assert swapped.statistic == pytest.approx(r.statistic)
    assert swapped.extra["null"] == pytest.approx(null)
    # Identical scorers tie with p == 1.
    tie = ss.Venkatraman(y_true, s1, s1).set_permutation(seed=42, n_permutations=32)()
    assert tie.statistic == pytest.approx(0.0)
    assert tie.pvalue == 1.0
    assert (tie.extra["null"] == 0.0).all()
    # Crossing curves with near-equal AUCs: DeLong sees no gap, Venkatraman does.
    ctrl = np.linspace(0.0, 1.0, 30)
    cross_cand = np.concatenate([ctrl, np.array([0.99] * 15 + [0.35] * 15)])
    cross_ref = np.concatenate([ctrl, np.full(30, 0.65)])
    y_cross = np.array([0] * 30 + [1] * 30)
    assert ss.DeLong(y_cross, cross_cand, cross_ref)().pvalue > 0.5
    assert (
        ss.DeLong(y_cross, cross_cand, cross_ref, inference="permutation")
        .set_permutation(seed=0, n_permutations=256)()
        .pvalue
        > 0.2
    )
    cross = ss.Venkatraman(y_cross, cross_cand, cross_ref).set_permutation(
        seed=0, n_permutations=256
    )()
    assert cross.statistic == pytest.approx(765.0)
    assert cross.pvalue < 0.05
