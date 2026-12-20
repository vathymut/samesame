from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

import samesame as ss


def _result(**overrides) -> ss.TestResult:
    values: dict[str, object] = {
        "pvalue": 0.5,
        "statistic": 0.1,
        "test_id": "rank_shift",
        "method": "permutation",
        "alternative": "two-sided",
    }
    values.update(overrides)
    return ss.TestResult(**values)  # type: ignore[arg-type]


def test_result_fields_are_fixed() -> None:
    assert [field.name for field in fields(ss.TestResult)] == [
        "pvalue",
        "statistic",
        "test_id",
        "method",
        "alternative",
    ]


def test_result_is_read_only() -> None:
    result = _result()
    assert isinstance(result.test_id, str)
    assert isinstance(result.method, str)
    assert isinstance(result.alternative, str)
    with pytest.raises(AttributeError):
        result.pvalue = 0.6  # type: ignore[misc]
    with pytest.raises(AttributeError):
        result.statistic = 0.2  # type: ignore[misc]


def test_result_equality_uses_every_field() -> None:
    left = _result()
    assert left == _result()
    assert hash(left) == hash(_result())
    assert left != _result(statistic=0.2)
    assert left != _result(alternative="greater")
    assert left != _result(test_id="adverse_shift")
    assert left != _result(method="asymptotic")
    assert "statistic=0.1" in repr(left)
    assert "rank_shift" in repr(left)


def test_result_accepts_cif_gof_fields() -> None:
    result = _result(
        test_id="cif_gof", method="wild_bootstrap", alternative="two-sided"
    )
    assert result.test_id == "cif_gof"
    assert result.method == "wild_bootstrap"
    assert result.alternative == "two-sided"


@pytest.mark.parametrize(
    ("overrides", "match", "error"),
    [
        ({"pvalue": 1.5}, "pvalue", ValueError),
        ({"pvalue": -0.1}, "pvalue", ValueError),
        ({"pvalue": np.nan}, "pvalue", ValueError),
        ({"statistic": np.nan}, "statistic", ValueError),
        ({"statistic": np.inf}, "statistic", ValueError),
        ({"alternative": "bogus"}, "alternative", ValueError),
        ({"alternative": None}, "alternative", TypeError),
        ({"test_id": "bogus"}, "test_id", ValueError),
        ({"test_id": 1}, "test_id", TypeError),
        ({"method": "bogus"}, "method", ValueError),
        ({"method": None}, "method", TypeError),
    ],
)
def test_result_rejects_invalid_invariants(
    overrides: dict[str, object], match: str, error: type[Exception]
) -> None:
    with pytest.raises(error, match=match):
        _result(**overrides)
