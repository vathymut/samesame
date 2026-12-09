from __future__ import annotations

import inspect
from dataclasses import fields

import numpy as np
import pytest
from conftest import (
    TWO_SAMPLE_HOLDERS,
    bad_scores,
    good_scores,
    labels_array,
    tiny_pair,
)

import samesame as ss
import samesame._inference as inference

_FIXED_DIRECTION = (*TWO_SAMPLE_HOLDERS, ss.Venkatraman)


@pytest.mark.parametrize("cls", (*_FIXED_DIRECTION, ss.DeLong))
def test_holders_are_not_callable(cls: type) -> None:
    assert "__call__" not in cls.__dict__


def test_public_api() -> None:
    assert set(ss.__all__) == {
        "DeLong",
        "Dsos",
        "MannWhitneyU",
        "TestResult",
        "Venkatraman",
        "Weights",
    }
    # Paired holders use labels, candidate, reference.
    assert list(inspect.signature(ss.DeLong).parameters) == [
        "labels",
        "candidate",
        "reference",
    ]
    assert list(inspect.signature(ss.Venkatraman).parameters) == [
        "labels",
        "candidate",
        "reference",
    ]
    assert list(inspect.signature(ss.MannWhitneyU).parameters) == [
        "candidate",
        "reference",
        "weights",
    ]
    assert list(inspect.signature(ss.Dsos).parameters) == [
        "candidate",
        "reference",
        "weights",
    ]
    # Weights is keyword-only; from_probabilities options are keyword-only.
    sig = inspect.signature(ss.MannWhitneyU)
    assert sig.parameters["weights"].kind is inspect.Parameter.KEYWORD_ONLY
    assert isinstance(
        inspect.getattr_static(ss.Weights, "from_probabilities"), classmethod
    )
    sig = inspect.signature(ss.Weights.from_probabilities)
    assert list(sig.parameters) == [
        "p_candidate",
        "p_reference",
        "shrinkage",
        "eps",
    ]
    assert sig.parameters["shrinkage"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["eps"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["shrinkage"].default == 0.5
    # Only DeLong selects an alternative; the other tests have a fixed direction.
    for method in (
        ss.MannWhitneyU.permutation,
        ss.Dsos.permutation,
        ss.Venkatraman.permutation,
    ):
        assert "alternative" not in inspect.signature(method).parameters
    params = inspect.signature(ss.DeLong.permutation).parameters
    assert params["alternative"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["alternative"].default == "two-sided"
    params = inspect.signature(ss.DeLong.asymptotic).parameters
    assert params["alternative"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["alternative"].default == "two-sided"


def _public_surface(cls: type) -> set[str]:
    return {name for name in dir(cls) if not name.startswith("_")}


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        (ss.MannWhitneyU, {"permutation", "statistic"}),
        (ss.Dsos, {"permutation", "statistic"}),
        (ss.Venkatraman, {"permutation", "statistic"}),
        (ss.DeLong, {"asymptotic", "permutation", "statistic"}),
    ],
)
def test_holder_public_surface(cls: type, expected: set[str]) -> None:
    assert _public_surface(cls) == expected


def test_weights_public_surface() -> None:
    expected_fields = ("candidate", "reference")
    assert [field.name for field in fields(ss.Weights)] == list(expected_fields)
    assert _public_surface(ss.Weights) - set(expected_fields) == {
        "ess",
        "from_probabilities",
    }


def test_holder_instance_behavior() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    two = ss.MannWhitneyU(tiny_cand, tiny_ref)
    assert isinstance(two.statistic, float)
    assert "n_candidate=2" in repr(two)
    assert "n_reference=2" in repr(two)
    assert "weighted=False" in repr(two)
    harm_holder = ss.Dsos(tiny_cand, tiny_ref)
    assert "MannWhitneyU" not in repr(harm_holder)
    weighted = ss.MannWhitneyU(
        tiny_cand, tiny_ref, weights=ss.Weights(np.ones(2), np.ones(2))
    )
    assert "weighted=True" in repr(weighted)
    for paired in (
        ss.DeLong(labels_array(), good_scores(), bad_scores()),
        ss.Venkatraman(labels_array(), good_scores(), bad_scores()),
    ):
        assert isinstance(paired.statistic, float)
        assert "n_samples=6" in repr(paired)


def test_statistic_without_resampling() -> None:
    tiny_cand, tiny_ref = tiny_pair()
    mwu = ss.MannWhitneyU(tiny_cand, tiny_ref)
    assert mwu.statistic == pytest.approx(1.0)
    dsos = ss.Dsos(tiny_cand, tiny_ref)
    assert 0.0 < dsos.statistic <= 1.0
    # Statistic matches the permutation result without running resamples.
    r_mwu = mwu.permutation(seed=42, n_permutations=16)
    assert r_mwu.statistic == pytest.approx(mwu.statistic)
    r_dsos = dsos.permutation(seed=42, n_permutations=16)
    assert r_dsos.statistic == pytest.approx(dsos.statistic)

    paired = ss.DeLong(labels_array(), good_scores(), bad_scores())
    assert paired.statistic == pytest.approx(paired.asymptotic().statistic)
    assert paired.statistic == pytest.approx(
        paired.permutation(seed=42, n_permutations=16).statistic
    )
    venk = ss.Venkatraman(labels_array(), good_scores(), bad_scores())
    assert venk.statistic == pytest.approx(4.0)
    assert venk.statistic == pytest.approx(
        venk.permutation(seed=42, n_permutations=16).statistic
    )


def test_permutation_options_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    real = inference.permutation_test

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(inference, "permutation_test", spy)
    tiny_cand, tiny_ref = tiny_pair()
    ss.MannWhitneyU(tiny_cand, tiny_ref).permutation(seed=42, n_permutations=8, batch=4)
    assert captured["batch"] == 4
    assert captured["n_resamples"] == 8
    assert captured["permutation_type"] == "pairings"
    assert captured["vectorized"] is True

    captured.clear()
    ss.DeLong(labels_array(), good_scores(), bad_scores()).permutation(
        alternative="less", seed=42, n_permutations=8, batch=4
    )
    assert captured["batch"] == 4
    assert captured["permutation_type"] == "samples"
    assert captured["alternative"] == "less"


def test_labels_param_name() -> None:
    labels = labels_array()
    good = good_scores()
    bad = bad_scores()
    # Positional still works; keyword is labels, not y_true.
    ss.DeLong(labels, good, bad)
    ss.Venkatraman(labels, good, bad)
    with pytest.raises(TypeError):
        ss.DeLong(y_true=labels, candidate=good, reference=bad)  # type: ignore[call-arg]


def test_error_messages_use_glossary() -> None:
    with pytest.raises(TypeError, match="candidate"):
        ss.MannWhitneyU({"a": 1}, np.array([0.1]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="labels"):
        ss.DeLong(np.array([0, 0, 1]), np.array([0.1, 0.2]), np.array([0.1, 0.2]))
