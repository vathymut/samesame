from __future__ import annotations

import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import samesame as ss
from samesame._cif_stats import build_cif_design


def _tiny_cif() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 2, 1, 0])
    grid = np.array([1.0, 2.0, 3.0])
    return times, events, grid


def _band(
    times: np.ndarray | None = None,
    events: np.ndarray | None = None,
    grid: np.ndarray | None = None,
    **kwargs,
) -> ss.CIFBand:
    if times is None:
        times, events, grid = _tiny_cif()
    assert events is not None and grid is not None
    defaults: dict[str, object] = {
        "cause": 1,
        "seed": 42,
        "n_bootstrap": 99,
    }
    defaults.update(kwargs)
    return ss.CIF(times, events).band(grid=grid, **defaults)  # type: ignore[arg-type]


def test_aalen_johansen_point_estimates_and_matrix() -> None:
    times, events, grid = _tiny_cif()
    design = build_cif_design(times, events, 1, grid)

    assert design.estimate == pytest.approx([0.25, 0.25, 0.5])
    assert (design.se > 0.0).tolist() == [True, True, True]
    assert design.at_risk.tolist() == [4, 3, 2]
    assert design.se == pytest.approx([0.1875, 0.1875, np.sqrt(11.0 / 288.0)])
    expected_matrix = np.array(
        [
            [0.1875, 0.1875, 0.125],
            [0.0, 0.0, -1.0 / 12.0],
            [0.0, 0.0, 0.125],
        ]
    )
    assert design.matrix == pytest.approx(expected_matrix)


def test_ties_use_pre_jump_values() -> None:
    times = np.array([1.0, 1.0, 2.0, 3.0])
    events = np.array([1, 2, 1, 0])
    grid = np.array([1.0, 2.0, 3.0])
    design = build_cif_design(times, events, 1, grid)

    assert design.estimate == pytest.approx([0.25, 0.5, 0.5])
    assert design.se == pytest.approx(
        [
            np.sqrt(0.1875**2 + 0.0625**2),
            np.sqrt(3.0 * 0.125**2),
            np.sqrt(3.0 * 0.125**2),
        ]
    )
    assert design.matrix[0, 0] == pytest.approx(0.1875)
    assert design.matrix[1, 0] == pytest.approx(-0.0625)


def test_more_than_two_competing_causes() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    events = np.array([1, 2, 3, 1, 0])
    grid = np.array([1.0, 3.0, 5.0])
    design = build_cif_design(times, events, 1, grid)

    assert design.estimate == pytest.approx([0.2, 0.2, 0.4])
    second = build_cif_design(times, events, 2, grid)
    assert second.estimate == pytest.approx([0.0, 0.2, 0.2])


def _expected_gap_statistic(
    band_type: str,
    predicted: np.ndarray,
) -> float:
    n = _tiny_cif()[0].size
    estimate = np.array([0.25, 0.25, 0.5])
    se = np.array([0.1875, 0.1875, np.sqrt(11.0 / 288.0)])
    neg_log = -np.log1p(-estimate)
    difference = np.log(neg_log) - np.log(-np.log1p(-predicted))
    if band_type == "equal_precision":
        weight = (1.0 - estimate) * neg_log / se
    else:
        rho_sq = n * se * se / ((1.0 - estimate) ** 2)
        weight = np.sqrt(n) * neg_log / (1.0 + rho_sq)
    return float(np.max(np.abs(weight * difference)))


def test_cif_band_has_expected_shape_bounds_and_fields() -> None:
    band = _band()
    assert band.grid == pytest.approx([1.0, 2.0, 3.0])
    assert band.estimate == pytest.approx([0.25, 0.25, 0.5])
    assert band.level == 0.95
    assert band.weighting == "equal_precision"
    assert band.cause == 1
    assert band.evaluated.tolist() == [True, True, True]
    assert (band.lower <= band.estimate).all()
    assert (band.estimate <= band.upper).all()
    assert (band.lower >= 0.0).all()
    assert (band.upper <= 1.0).all()
    assert "CIFBand" in repr(band)
    assert "cause=1" in repr(band)
    assert "weighting='equal_precision'" in repr(band)
    assert "level=0.95" in repr(band)
    with pytest.raises(TypeError):
        hash(band)
    for name in ("grid", "estimate", "lower", "upper", "evaluated"):
        assert not getattr(band, name).flags.writeable
    with pytest.raises(ValueError):
        band.estimate[0] = 0.5
    with pytest.raises(ValueError):
        band.grid[0] = 0.5
    with pytest.raises(ValueError):
        band.evaluated[0] = False
    with pytest.raises(FrozenInstanceError):
        band.level = 0.9  # type: ignore[misc]


def test_cif_band_threshold_options_trim_evaluated() -> None:
    times, events, grid = _tiny_cif()
    base = _band(times, events, grid)
    assert base.evaluated.tolist() == [True, True, True]
    trimmed = _band(times, events, grid, boundary_margin=0.4)
    assert trimmed.evaluated.tolist() == [False, False, True]
    risk_trimmed = _band(times, events, grid, min_at_risk=3)
    assert risk_trimmed.evaluated.tolist() == [True, True, False]
    with pytest.raises(ValueError, match="no evaluated interior point"):
        _band(times, events, np.array([1.0, 2.0]), boundary_margin=0.3)
    with pytest.raises(ValueError, match="no evaluated interior point"):
        _band(times, events, grid, min_at_risk=5)
    with pytest.raises(ValueError, match="no evaluated interior point"):
        ss.CIF(times, events).band(
            grid=np.array([0.5]),
            cause=1,
            seed=0,
            n_bootstrap=9,
        )


def test_cif_band_hall_wellner_option() -> None:
    times, events, grid = _tiny_cif()
    equal = _band(times, events, grid)
    hall = _band(times, events, grid, weighting="hall_wellner")
    assert hall.weighting == "hall_wellner"
    assert hall.evaluated.tolist() == [True, True, True]
    assert hall.lower == pytest.approx([0.02928585, 0.02928585, 0.18601574], rel=1e-6)
    assert hall.upper == pytest.approx([0.93823301, 0.93823301, 0.90313153], rel=1e-6)
    assert not np.array_equal(equal.lower, hall.lower)
    predicted = np.array([0.25, 0.4, 0.55])
    assert equal.gof_test(predicted).statistic == pytest.approx(
        _expected_gap_statistic("equal_precision", predicted)
    )
    assert hall.gof_test(predicted).statistic == pytest.approx(
        _expected_gap_statistic("hall_wellner", predicted)
    )
    assert equal.gof_test(predicted).statistic != pytest.approx(
        hall.gof_test(predicted).statistic
    )


def test_cif_band_keeps_full_grid_and_marks_zero_width_points() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 2, 1, 0])
    grid = np.array([0.5, 1.0, 2.0, 3.0])
    band = _band(times, events, grid)

    assert band.grid == pytest.approx([0.5, 1.0, 2.0, 3.0])
    assert band.estimate[0] == 0.0
    assert band.lower[0] == band.upper[0] == 0.0
    assert band.estimate[1] == pytest.approx(0.25)
    assert band.evaluated.tolist() == [False, True, True, True]


def test_cif_band_direct_construction_is_not_supported() -> None:
    band = _band()
    with pytest.raises(TypeError, match="takes no arguments"):
        ss.CIFBand(
            grid=band.grid,
            estimate=band.estimate,
            lower=band.lower,
            upper=band.upper,
            level=band.level,
            weighting=band.weighting,
            cause=band.cause,
            evaluated=band.evaluated,
        )


def test_cif_band_equality_uses_public_fields() -> None:
    times, events, grid = _tiny_cif()
    equal = _band(times, events, grid)
    hall = _band(times, events, grid, weighting="hall_wellner")
    assert equal == _band(times, events, grid)
    assert equal != hall
    assert equal != object()


def test_cif_band_copies_input_arrays_on_construction() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid)
    grid[0] = 99.0
    assert band.grid[0] == pytest.approx(1.0)


def test_cif_band_clips_to_unit_interval() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 2, 1, 0])
    grid = np.array([1.0, 2.0, 3.0])
    band = _band(times, events, grid, level=0.999, n_bootstrap=1)
    assert (band.lower >= 0.0).all()
    assert (band.upper <= 1.0).all()


def test_cif_band_seed_repeatability() -> None:
    times, events, grid = _tiny_cif()
    cif = ss.CIF(times, events)
    plain = cif.band(grid=grid, cause=1, seed=123, n_bootstrap=21)
    again = cif.band(grid=grid, cause=1, seed=123, n_bootstrap=21)
    generator = cif.band(
        grid=grid,
        cause=1,
        seed=np.random.default_rng(123),
        n_bootstrap=21,
    )
    sequence = cif.band(
        grid=grid,
        cause=1,
        seed=np.random.SeedSequence(123),
        n_bootstrap=21,
    )
    assert plain == again
    assert plain == sequence
    # Generator streams match only when reset to the same state.
    fresh = cif.band(
        grid=grid,
        cause=1,
        seed=np.random.default_rng(123),
        n_bootstrap=21,
    )
    assert generator == fresh


def test_cif_band_default_seed_is_repeatable() -> None:
    times, events, grid = _tiny_cif()
    cif = ss.CIF(times, events)
    left = cif.band(grid=grid, cause=1, n_bootstrap=15)
    right = cif.band(grid=grid, cause=1, n_bootstrap=15)
    assert left == right


def test_gof_test_statistic_uses_weighted_supremum() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid)
    predicted = np.array([0.25, 0.4, 0.55])
    result = band.gof_test(predicted)

    expected = _expected_gap_statistic("equal_precision", predicted)
    assert result.statistic == pytest.approx(expected)
    assert result.test_id == "cif_gof"
    assert result.method == "wild_bootstrap"
    assert result.alternative == "two-sided"
    assert 0.0 < result.pvalue <= 1.0
    assert result.pvalue >= 1.0 / 100.0


def test_gof_test_rejects_subject_matrix() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid)
    marginal = np.array([0.25, 0.4, 0.55])
    with pytest.raises(ValueError, match="shape"):
        band.gof_test(np.tile(marginal, (times.size, 1)))


def test_gof_test_pvalue_is_monotone_in_discrepancy() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=199)
    observed = band.estimate
    close = band.gof_test(observed + 0.01)
    middle = band.gof_test(observed + 0.1)
    far = band.gof_test(np.full_like(observed, 0.99))
    assert close.pvalue >= middle.pvalue >= far.pvalue
    assert far.statistic > middle.statistic > close.statistic


def test_gof_test_minimum_pvalue_and_exact_fit() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    observed = band.estimate
    assert band.gof_test(observed).pvalue == 1.0
    far = band.gof_test(np.full_like(observed, 0.99))
    assert far.pvalue == pytest.approx(0.1)
    assert far.pvalue >= 1.0 / 10.0


def test_gof_test_reuses_cached_bootstrap_maxima() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=15)
    predicted = np.array([0.25, 0.4, 0.55])
    first = band.gof_test(predicted)
    second = band.gof_test(predicted)
    assert first == second


def test_gof_test_warns_when_predicted_curve_decreases() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    decreasing = np.array([0.5, 0.4, 0.3])
    with pytest.warns(UserWarning, match="decrease"):
        result = band.gof_test(decreasing)
    assert 0.0 < result.pvalue <= 1.0


def test_gof_test_ignores_zero_variance_points_in_statistic() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 2, 1, 0])
    grid = np.array([0.5, 1.0, 2.0, 3.0])
    band = _band(times, events, grid, n_bootstrap=9)
    predicted = np.zeros(grid.size)
    predicted[1:] = band.estimate[1:]
    # Index 0 has zero variance and must not affect the statistic.
    assert band.gof_test(predicted).statistic == pytest.approx(0.0)
    predicted[0] = 0.1
    with pytest.warns(UserWarning, match="not evaluated"):
        assert band.gof_test(predicted).statistic == pytest.approx(0.0)


def test_gof_test_warns_for_unevaluated_observed_estimate() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, boundary_margin=0.3, n_bootstrap=9)
    assert band.evaluated.tolist() == [False, False, True]
    predicted = band.estimate.copy()
    predicted[:2] = 0.0
    with pytest.warns(UserWarning, match="not evaluated"):
        result = band.gof_test(predicted)
    assert result.statistic == pytest.approx(0.0)


def test_gof_test_requires_interior_predicted_on_evaluated_points() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    with pytest.raises(ValueError, match="pass an interior grid"):
        band.gof_test(np.array([0.0, 0.4, 0.55]))
    with pytest.raises(ValueError, match="pass an interior grid"):
        band.gof_test(np.array([0.25, 0.4, 1.0]))


def test_gof_test_validates_predicted() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    good = np.full(grid.size, 0.3)
    with pytest.raises(ValueError, match="shape"):
        band.gof_test(np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="shape"):
        band.gof_test(np.full((times.size, grid.size), 0.3))
    with pytest.raises(ValueError, match="shape"):
        band.gof_test(np.ones((1, 1, grid.size)))
    with pytest.raises(ValueError, match="finite"):
        nonfinite = good.copy()
        nonfinite[0] = np.nan
        band.gof_test(nonfinite)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        band.gof_test(good + 1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        band.gof_test(good - 1.0)
    with pytest.raises(TypeError, match="array-like of numbers"):
        band.gof_test({"a": 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="numbers"):
        band.gof_test(np.array(["bad"] * grid.size))  # type: ignore[arg-type]


def test_multipliers_are_poisson_minus_one(monkeypatch: pytest.MonkeyPatch) -> None:
    import samesame._cif_stats as cif_stats

    calls: list[tuple[float, int | None]] = []
    real_default_rng = np.random.default_rng

    class SpyGenerator:
        def __init__(self, rng):
            self._rng = rng

        def poisson(self, lam: float, size: int | None = None):
            calls.append((lam, size))
            return self._rng.poisson(lam, size=size)

    def spy(seed):
        return SpyGenerator(real_default_rng(seed))

    monkeypatch.setattr(cif_stats.np.random, "default_rng", spy)
    times, events, grid = _tiny_cif()
    _band(times, events, grid, n_bootstrap=3)
    assert calls == [(1.0, times.size)] * 3


_BASE_DATA = {
    "times": np.array([1.0, 2.0]),
    "events": np.array([1, 2]),
}
_INVALID_CIF_DATA = [
    ({"times": np.array([]), "events": np.array([])}, "times", ValueError),
    (
        {"times": np.array([0.0, 1.0]), "events": np.array([1, 1])},
        "positive",
        ValueError,
    ),
    (
        {"times": np.array([-1.0, 1.0]), "events": np.array([1, 1])},
        "positive",
        ValueError,
    ),
    (
        {"times": np.array([1.0, np.inf]), "events": np.array([1, 1])},
        "finite",
        ValueError,
    ),
    ({"events": np.array([1])}, "events", ValueError),
    ({"events": np.array([-1, 1])}, "non-negative", ValueError),
    ({"events": np.array([1.5, 1.0])}, "integer", ValueError),
]


@pytest.mark.parametrize(("overrides", "match", "error"), _INVALID_CIF_DATA)
def test_cif_rejects_invalid_data(
    overrides: dict[str, object], match: str, error: type[Exception]
) -> None:
    kwargs = {**_BASE_DATA, **overrides}
    with pytest.raises(error, match=match):
        ss.CIF(**kwargs)  # type: ignore[arg-type]


_BASE_BAND = {
    "grid": np.array([1.0]),
    "cause": 1,
}
_INVALID_CIF_BAND_INPUTS = [
    ({"events": np.array([0, 2])}, {"cause": 1}, "does not occur", ValueError),
    ({}, {"cause": 0}, "cause", ValueError),
    ({}, {"cause": 9}, "does not occur", ValueError),
    ({}, {"cause": 1.0}, "cause", TypeError),
    ({}, {"grid": np.array([0.0])}, "positive", ValueError),
    ({}, {"grid": np.array([1.0, 1.0])}, "strictly increasing", ValueError),
    ({}, {"grid": np.array([2.0, 1.0])}, "strictly increasing", ValueError),
    ({}, {"grid": np.array([2.5])}, "max", ValueError),
    ({}, {"weighting": "bogus"}, "weighting", ValueError),
    ({}, {"weighting": 1}, "weighting", TypeError),
    ({}, {"boundary_margin": -0.1}, "boundary_margin", ValueError),
    ({}, {"boundary_margin": 0.5}, "boundary_margin", ValueError),
    ({}, {"boundary_margin": np.nan}, "boundary_margin", ValueError),
    ({}, {"boundary_margin": "0.1"}, "boundary_margin", TypeError),
    ({}, {"min_at_risk": 0}, "min_at_risk", ValueError),
    ({}, {"min_at_risk": -1}, "min_at_risk", ValueError),
    ({}, {"min_at_risk": 1.5}, "min_at_risk", TypeError),
    ({}, {"min_at_risk": True}, "min_at_risk", TypeError),
    ({}, {"level": 0.0}, "level", ValueError),
    ({}, {"level": 1.0}, "level", ValueError),
    ({}, {"level": np.nan}, "level", ValueError),
    ({}, {"level": "0.9"}, "level", TypeError),
    ({}, {"n_bootstrap": 0}, "n_bootstrap", ValueError),
    ({}, {"n_bootstrap": -5}, "n_bootstrap", ValueError),
    ({}, {"n_bootstrap": 1.5}, "n_bootstrap", TypeError),
    ({}, {"n_bootstrap": True}, "n_bootstrap", TypeError),
    ({}, {"n_bootstrap": "1"}, "n_bootstrap", TypeError),
]


@pytest.mark.parametrize(
    ("data_overrides", "band_overrides", "match", "error"),
    _INVALID_CIF_BAND_INPUTS,
)
def test_cif_band_rejects_invalid_inputs(
    data_overrides: dict[str, object],
    band_overrides: dict[str, object],
    match: str,
    error: type[Exception],
) -> None:
    data = {**_BASE_DATA, **data_overrides}
    cif = ss.CIF(**data)  # type: ignore[arg-type]
    kwargs = {**_BASE_BAND, **band_overrides}
    with pytest.raises(error, match=match):
        cif.band(**kwargs)  # type: ignore[arg-type]


def test_cif_band_requires_cause() -> None:
    times, events, grid = _tiny_cif()
    with pytest.raises(TypeError, match="cause"):
        ss.CIF(times, events).band(grid=grid)  # type: ignore[call-arg]


def test_predicted_constant_curve_does_not_warn() -> None:
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    predicted = np.full(grid.size, 0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        band.gof_test(predicted)


def test_cif_stores_read_only_copies() -> None:
    times, events, _ = _tiny_cif()
    cif = ss.CIF(times, events)
    times[0] = 99.0
    events[0] = 2
    assert cif.times[0] == pytest.approx(1.0)
    assert cif.events[0] == 1
    assert not cif.times.flags.writeable
    assert not cif.events.flags.writeable
    assert repr(cif) == "CIF(n=4)"
    assert cif == ss.CIF(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 2, 1, 0]))


def test_cif_band_to_polars_long_frame() -> None:
    polars = pytest.importorskip("polars")
    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    frame = band.to_polars()

    assert isinstance(frame, polars.DataFrame)
    assert frame.columns == [
        "time",
        "curve",
        "value",
        "evaluated",
        "cause",
        "level",
        "weighting",
    ]
    assert frame.height == 3 * grid.size
    assert frame["curve"].to_list() == [
        curve for _ in grid for curve in ("estimate", "lower", "upper")
    ]
    for curve, values in (
        ("estimate", band.estimate),
        ("lower", band.lower),
        ("upper", band.upper),
    ):
        rows = frame.filter(polars.col("curve") == curve)
        assert rows["time"].to_list() == pytest.approx(grid.tolist())
        assert rows["value"].to_list() == pytest.approx(values.tolist())
        assert rows["evaluated"].to_list() == band.evaluated.tolist()
    assert frame["cause"].unique().to_list() == [1]
    assert frame["level"].unique().to_list() == [0.95]
    assert frame["weighting"].unique().to_list() == ["equal_precision"]


def test_cif_band_to_polars_requires_polars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    times, events, grid = _tiny_cif()
    band = _band(times, events, grid, n_bootstrap=9)
    monkeypatch.setitem(sys.modules, "polars", None)
    with pytest.raises(ImportError, match=r"samesame\[frames\]"):
        band.to_polars()
