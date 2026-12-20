from __future__ import annotations

import inspect
from dataclasses import fields
from typing import get_args, get_type_hints

import numpy as np
import pytest
from conftest import (
    assert_permutation_option_guards,
    bad_scores,
    good_scores,
    labels_array,
    tiny_pair,
)

import samesame as ss
import samesame._inference as inference


def test_public_api() -> None:
    assert set(ss.__all__) == {
        "CIF",
        "CIFBand",
        "OverlapWeights",
        "TestResult",
        "adverse_shift",
        "auroc_difference",
        "rank_shift",
        "roc_curve_difference",
    }
    # Old names and holder classes are removed.
    for name in (
        "Overlap",
        "cif_band",
        "dsos",
        "delong",
        "venkatraman",
        "CumulativeIncidentFunctionBand",
        "MannWhitneyU",
        "Dsos",
        "DeLong",
        "Venkatraman",
    ):
        assert not hasattr(ss, name)

    signatures = [
        (
            ss.rank_shift,
            [
                "candidate",
                "reference",
                "alternative",
                "overlap_weights",
                "seed",
                "n_permutations",
                "batch",
            ],
            ("alternative", "overlap_weights", "seed", "n_permutations", "batch"),
        ),
        (
            ss.adverse_shift,
            [
                "candidate",
                "reference",
                "overlap_weights",
                "seed",
                "n_permutations",
                "batch",
            ],
            ("overlap_weights", "seed", "n_permutations", "batch"),
        ),
        (
            ss.auroc_difference,
            [
                "labels",
                "candidate",
                "reference",
                "method",
                "alternative",
                "seed",
                "n_permutations",
                "batch",
            ],
            ("method", "alternative", "seed", "n_permutations", "batch"),
        ),
        (
            ss.roc_curve_difference,
            ["labels", "candidate", "reference", "seed", "n_permutations", "batch"],
            ("seed", "n_permutations", "batch"),
        ),
        (
            ss.CIF.band,
            [
                "self",
                "grid",
                "cause",
                "weighting",
                "boundary_margin",
                "min_at_risk",
                "level",
                "seed",
                "n_bootstrap",
            ],
            (
                "grid",
                "cause",
                "weighting",
                "boundary_margin",
                "min_at_risk",
                "level",
                "seed",
                "n_bootstrap",
            ),
        ),
    ]
    for func, parameters, keyword_only in signatures:
        sig = inspect.signature(func)
        assert list(sig.parameters) == parameters
        for name in keyword_only:
            assert sig.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY

    for func in (ss.auroc_difference, ss.roc_curve_difference):
        for name in ("labels", "candidate", "reference"):
            assert (
                inspect.signature(func).parameters[name].kind
                is inspect.Parameter.POSITIONAL_OR_KEYWORD
            )

    cif_sig = inspect.signature(ss.CIF.band)
    assert cif_sig.parameters["cause"].default is inspect.Parameter.empty
    assert cif_sig.parameters["weighting"].default == "equal_precision"
    assert cif_sig.parameters["boundary_margin"].default == 0.0
    assert cif_sig.parameters["min_at_risk"].default == 1
    assert cif_sig.parameters["level"].default == 0.95
    assert cif_sig.parameters["seed"].default == 0
    assert cif_sig.parameters["n_bootstrap"].default == 1999
    assert (
        inspect.signature(ss.rank_shift).parameters["alternative"].default
        == "two-sided"
    )
    assert (
        inspect.signature(ss.auroc_difference).parameters["method"].default
        == "asymptotic"
    )

    assert isinstance(
        inspect.getattr_static(ss.OverlapWeights, "from_probs"), classmethod
    )
    assert not hasattr(ss.OverlapWeights, "from_weights")
    sig = inspect.signature(ss.OverlapWeights.from_probs)
    assert list(sig.parameters) == ["p_candidate", "p_reference", "shrinkage", "eps"]
    for name in ("shrinkage", "eps"):
        assert sig.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["shrinkage"].default == 0.5

    # Directional functions spell their accepted directions in the annotation.
    def _lit_args(tp) -> set[str]:
        while hasattr(tp, "__value__"):
            tp = tp.__value__
        return set(get_args(tp))

    hints = get_type_hints(ss.rank_shift, include_extras=True)
    assert _lit_args(hints["alternative"]) == {"two-sided", "greater", "less"}
    hints = get_type_hints(ss.auroc_difference, include_extras=True)
    assert _lit_args(hints["alternative"]) == {"two-sided", "greater", "less"}
    # One-sided functions take no alternative parameter.
    assert "alternative" not in inspect.signature(ss.adverse_shift).parameters
    assert "alternative" not in inspect.signature(ss.roc_curve_difference).parameters


def test_overlap_weights_public_surface() -> None:
    expected_fields = ("candidate", "reference")
    assert [field.name for field in fields(ss.OverlapWeights)] == list(expected_fields)
    assert {name for name in dir(ss.OverlapWeights) if not name.startswith("_")} - set(
        expected_fields
    ) == {"ess", "from_probs"}


def test_cif_band_public_surface() -> None:
    expected_fields = (
        "grid",
        "estimate",
        "lower",
        "upper",
        "level",
        "weighting",
        "cause",
        "evaluated",
    )
    band_class = ss.CIFBand
    public_fields = [
        field.name for field in fields(band_class) if not field.name.startswith("_")
    ]
    assert public_fields == list(expected_fields)
    assert {name for name in dir(band_class) if not name.startswith("_")} - set(
        expected_fields
    ) == {"gof_test", "to_polars"}


def test_cif_public_surface() -> None:
    expected_fields = ("times", "events")
    assert [field.name for field in fields(ss.CIF)] == list(expected_fields)
    assert {name for name in dir(ss.CIF) if not name.startswith("_")} - set(
        expected_fields
    ) == {"band"}


def test_functions_are_not_methods() -> None:
    for func in (
        ss.rank_shift,
        ss.adverse_shift,
        ss.auroc_difference,
        ss.roc_curve_difference,
    ):
        assert inspect.isfunction(func)


def test_result_carries_statistic() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    r_shift = ss.rank_shift(tiny_cand, tiny_ref, seed=42, n_permutations=16)
    assert r_shift.statistic == pytest.approx(1.0)
    r_adverse = ss.adverse_shift(tiny_cand, tiny_ref, seed=42, n_permutations=16)
    assert 0.0 < r_adverse.statistic <= 1.0

    labels = labels_array()
    good, bad = good_scores(), bad_scores()
    assert ss.auroc_difference(
        labels=labels, candidate=good, reference=bad
    ).statistic == (
        pytest.approx(
            ss.auroc_difference(
                labels=labels,
                candidate=good,
                reference=bad,
                method="permutation",
                seed=42,
                n_permutations=16,
            ).statistic
        )
    )
    venk = ss.roc_curve_difference(
        labels=labels, candidate=good, reference=bad, seed=42, n_permutations=16
    )
    assert venk.statistic == pytest.approx(4.0)


def test_directional_alternatives() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    assert (
        ss.rank_shift(tiny_cand, tiny_ref, seed=42, n_permutations=16).alternative
        == "two-sided"
    )
    assert (
        ss.rank_shift(
            tiny_cand, tiny_ref, alternative="greater", seed=42, n_permutations=16
        ).alternative
        == "greater"
    )
    assert (
        ss.rank_shift(
            tiny_cand, tiny_ref, alternative="less", seed=42, n_permutations=16
        ).alternative
        == "less"
    )
    assert (
        ss.adverse_shift(tiny_cand, tiny_ref, seed=42, n_permutations=16).alternative
        == "greater"
    )
    # adverse_shift and roc_curve_difference take no alternative.
    with pytest.raises(TypeError):
        ss.adverse_shift(
            tiny_cand, tiny_ref, alternative="greater", seed=42, n_permutations=16
        )  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ss.roc_curve_difference(
            labels=labels_array(),
            candidate=good_scores(),
            reference=bad_scores(),
            alternative="greater",  # type: ignore[call-arg]
            seed=42,
            n_permutations=16,
        )
    with pytest.raises(ValueError, match="alternative"):
        ss.rank_shift(tiny_cand, tiny_ref, alternative="bogus")  # type: ignore[arg-type]
    # None and Alternative members are never accepted.
    with pytest.raises(TypeError, match="must be str"):
        ss.rank_shift(tiny_cand, tiny_ref, alternative=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be str"):
        ss.auroc_difference(
            labels=labels_array(),
            candidate=good_scores(),
            reference=bad_scores(),
            alternative=None,  # type: ignore[arg-type]
        )


def test_auroc_difference_method_dispatch() -> None:
    labels = labels_array()
    good, bad = good_scores(), bad_scores()
    asymptotic = ss.auroc_difference(labels=labels, candidate=good, reference=bad)
    assert asymptotic.method == "asymptotic"
    permuted = ss.auroc_difference(
        labels=labels,
        candidate=good,
        reference=bad,
        method="permutation",
        seed=42,
        n_permutations=16,
    )
    assert permuted.method == "permutation"
    assert permuted.statistic == pytest.approx(asymptotic.statistic)
    with pytest.raises(ValueError, match="method"):
        ss.auroc_difference(
            labels=labels, candidate=good, reference=bad, method="bogus"
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method"):
        ss.auroc_difference(
            labels=labels,
            candidate=good,
            reference=bad,
            method="wild_bootstrap",  # type: ignore[arg-type]
        )


def test_permutation_options_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    real = inference.run_permutation

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(inference, "run_permutation", spy)
    tiny_cand, tiny_ref = tiny_pair()
    ss.rank_shift(tiny_cand, tiny_ref, seed=42, n_permutations=8, batch=4)
    assert captured["batch"] == 4
    assert captured["n_permutations"] == 8
    assert captured["permutation_type"] == "pairings"
    assert captured["alternative"].value == "two-sided"

    captured.clear()
    ss.auroc_difference(
        labels=labels_array(),
        candidate=good_scores(),
        reference=bad_scores(),
        method="permutation",
        alternative="less",
        seed=42,
        n_permutations=8,
        batch=4,
    )
    assert captured["batch"] == 4
    assert captured["permutation_type"] == "samples"
    assert captured["alternative"].value == "less"


def test_run_permutation_guards_sample_count() -> None:
    from samesame._rank_stats import rank_shift_null

    vec = rank_shift_null(
        order=np.array([0, 1]), ends=np.array([1]), weight_sorted=None
    )
    with pytest.raises(ValueError, match="expects 2 samples"):
        inference.run_permutation(
            (np.array([0, 1]),),
            vec,
            permutation_type="samples",
            alternative=inference.Alternative.TWO_SIDED,
            seed=0,
            n_permutations=4,
            batch=None,
        )


def test_paired_data_accepts_positional_and_keyword() -> None:
    labels = labels_array()
    good = good_scores()
    bad = bad_scores()
    assert ss.auroc_difference(labels, good, bad) == ss.auroc_difference(
        labels=labels, candidate=good, reference=bad
    )
    assert ss.roc_curve_difference(
        labels, good, bad, seed=42, n_permutations=16
    ) == ss.roc_curve_difference(
        labels=labels,
        candidate=good,
        reference=bad,
        seed=42,
        n_permutations=16,
    )


def test_permutation_option_guards() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    labels = labels_array()
    good, bad = good_scores(), bad_scores()
    assert_permutation_option_guards(
        lambda **kwargs: ss.rank_shift(tiny_cand, tiny_ref, **kwargs)
    )
    assert_permutation_option_guards(
        lambda **kwargs: ss.adverse_shift(tiny_cand, tiny_ref, **kwargs)
    )
    assert_permutation_option_guards(
        lambda **kwargs: ss.auroc_difference(
            labels=labels, candidate=good, reference=bad, method="permutation", **kwargs
        )
    )
    assert_permutation_option_guards(
        lambda **kwargs: ss.roc_curve_difference(
            labels=labels, candidate=good, reference=bad, **kwargs
        )
    )


def test_error_messages_use_glossary() -> None:
    with pytest.raises(TypeError, match="candidate"):
        ss.rank_shift({"a": 1}, np.array([0.1]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="labels"):
        ss.auroc_difference(
            labels=np.array([0, 0, 1]),
            candidate=np.array([0.1, 0.2]),
            reference=np.array([0.1, 0.2]),
        )
