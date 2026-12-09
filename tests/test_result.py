from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

import samesame as ss


def _result(**overrides) -> ss.TestResult:
    values: dict[str, object] = {
        "pvalue": 0.5,
        "statistic": 0.1,
        "test_name": "Mann-Whitney U (permutation)",
        "alternative": "two-sided",
    }
    values.update(overrides)
    return ss.TestResult(**values)  # type: ignore[arg-type]


def test_result_fields_are_fixed() -> None:
    assert [field.name for field in fields(ss.TestResult)] == [
        "pvalue",
        "statistic",
        "test_name",
        "alternative",
    ]


def test_result_is_read_only() -> None:
    result = _result()
    assert isinstance(result.test_name, str)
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
    assert "statistic=0.1" in repr(left)
    assert "Mann-Whitney U (permutation)" in repr(left)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"pvalue": 1.5}, "pvalue"),
        ({"pvalue": -0.1}, "pvalue"),
        ({"pvalue": np.nan}, "pvalue"),
        ({"alternative": "bogus"}, "alternative"),
    ],
)
def test_result_rejects_invalid_invariants(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _result(**overrides)
