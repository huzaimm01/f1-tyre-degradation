"""Tests for the four wet-weather fixes: drying, second wet stops,
VSC pit loss measured separately, and the wet wear slope."""
import json

import pytest

from tyremodel import conditions as cond
from tyremodel.conditions import RaceConditions, pick_vsc_pit_loss
from tyremodel.data import load_laps_csv
from tyremodel.features import COMPOUNDS
from tyremodel.strategy import (
    RaceParams,
    _stint_corrected_sum,
    backtest,
    load_strategy_model,
    measure_pit_loss,
    search_strategy,
)


def _rain_params(total_laps=30, rain_start=12, rain_end=None, dry_lap=None,
                 wet_delta=8.0, wet_wear_slope=None, wear_slope=0.05,
                 sc_periods=None, sc_loss=16.52, vsc_loss=None):
    params = RaceParams(
        race="Test GP",
        baseline_corrected_s=90.0,
        wear_slope_raw=wear_slope,
        wear_slope_used=wear_slope,
        clipped=False,
        compound_offset_s={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.18},
        degradation_by_compound={},
        linear_mae_s=0.5,
        total_laps=total_laps,
        pit_loss_s=25.0,
    )
    params.conditions = RaceConditions(
        sc_periods=sc_periods or [],
        sc_pit_loss_s=sc_loss,
        vsc_pit_loss_s=vsc_loss,
        rain_start_lap=rain_start,
        rain_end_lap=rain_end,
        dry_lap=dry_lap,
        rain_level="light",
        wet_compound="INTERMEDIATE",
        wet_delta_s=wet_delta,
        wet_delta_source="test",
        wet_delta_by_compound={"INTERMEDIATE": wet_delta, "WET": 17.4},
        wet_wear_slope_s=wet_wear_slope,
        slicks_penalty_s=15.0,
        slicks_penalty_source="test",
    )
    return params


# ---------------------------------------------------------------------------
# (a) Drying
# ---------------------------------------------------------------------------

def test_detect_events_drying_real_british_2025():
    laps = load_laps_csv("data/2025-british-grand-prix.csv")
    events = cond.detect_events(laps)
    assert events["rain_start_lap"] == 1
    assert events["rain_end_lap"] == 42
    assert events["dry_lap"] == 43


def test_detect_events_drying_real_canadian_2024():
    laps = load_laps_csv("data/2024-canadian-grand-prix.csv")
    events = cond.detect_events(laps)
    assert events["rain_start_lap"] == 1
    assert events["rain_end_lap"] == 44
    assert events["dry_lap"] == 45


def test_detect_events_no_drying_when_rain_runs_to_the_end():
    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    events = cond.detect_events(laps)
    assert events["rain_start_lap"] == 61
    assert events["rain_end_lap"] == 72
    assert events["dry_lap"] is None
    laps = load_laps_csv("data/2023-singapore-grand-prix.csv")
    events = cond.detect_events(laps)
    assert events["rain_start_lap"] is None
    assert events["rain_end_lap"] is None
    assert events["dry_lap"] is None


def test_drying_rate_measured():
    laps = load_laps_csv("data/2025-british-grand-prix.csv")
    rate, n = cond.measure_drying_rate(laps, 1, 42)
    assert rate is not None and rate < -0.1  # penalty shrinks as it dries
    assert n >= 10
    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    rate, n = cond.measure_drying_rate(laps, 61, 72)
    # Not measurable: only 8 laps in that window have clean wet laps
    # (most laps 63-66 are pit laps under the VSC/safety car), and the
    # rain kept falling anyway, so there is no drying to measure.
    assert rate is None and n < 10


def test_switch_back_to_slicks_when_drying():
    """After the track dries, the search switches back to slicks."""
    params = _rain_params(total_laps=30, rain_start=12, rain_end=15,
                          dry_lap=18, wet_wear_slope=0.0)
    result = search_strategy(params, "VER", "MEDIUM", driver_offset_s=0.0)
    assert result.best.compounds[-1] in COMPOUNDS
    assert result.best.pit_laps[-1] == 18
    assert result.best.stints[-1].compound == "SOFT"  # fastest dry offset
    # The wet stint runs 12-17, then slicks to the end.
    assert [s.compound for s in result.best.stints] == [
        "MEDIUM", "INTERMEDIATE", "SOFT"]


def test_no_switch_back_without_drying():
    params = _rain_params(total_laps=30, rain_start=12, rain_end=None,
                          dry_lap=None, wet_wear_slope=0.0)
    result = search_strategy(params, "VER", "MEDIUM", driver_offset_s=0.0)
    assert result.best.compounds[-1] == "INTERMEDIATE"
    assert result.best.pit_laps[-1] == 12


def test_switch_back_real_british_2025():
    """2025 Britain dried from lap 43; every predicted driver switches
    back to a dry compound there (the race was wet from lap 1, so this
    also exercises the rain-at-lap-1 path)."""
    laps = load_laps_csv("data/2025-british-grand-prix.csv")
    models = load_strategy_model("results/strategy_model.json")
    params = models["2025 British Grand Prix"]
    params.total_laps = int(laps["LapNumber"].max())
    params.pit_loss_s = measure_pit_loss(laps)["median_s"]
    conditions, _ = cond.conditions_from_laps(laps)
    params.conditions = conditions
    assert conditions.dry_lap == 43
    from tyremodel.cli import _entries_for_race

    cache = json.load(open("results/qualifying.json"))
    offsets = cache["2025 British Grand Prix"]["offset_s"]
    grid = cache["2025 British Grand Prix"].get("grid", {})
    entries, _ = _entries_for_race(laps, offsets, grid)
    result = backtest(params, entries, laps,
                      cache["2025 British Grand Prix"]["classification"])
    assert result["conditions_check"]["rain"]["dry_lap"] == 43
    assert result["conditions_check"]["rain"]["n_predicted_second_wet_stops"] > 0
    for row in result["rows"]:
        assert row["predicted_compounds"][-1] in COMPOUNDS
        assert row["predicted_pit_laps"][-1] == 43


def test_rain_at_lap_1_search_runs():
    """A race whose rain starts on lap 1 starts on the wet compound."""
    params = _rain_params(total_laps=20, rain_start=1, rain_end=10,
                          dry_lap=11, wet_wear_slope=0.0)
    result = search_strategy(params, "VER", "INTERMEDIATE", driver_offset_s=0.0)
    assert result.best.stints[0].compound == "INTERMEDIATE"
    assert result.best.stints[0].start_lap == 1


# ---------------------------------------------------------------------------
# (b) Second wet stop
# ---------------------------------------------------------------------------

def test_second_wet_stop_when_vsc_makes_it_cheap():
    """Fresh inters at lap 20 under a VSC: the wear gain (110 lap-ages
    at 0.14 s/lap = 15.4 s) beats the 2.0 s VSC pit loss, so the search
    takes a second wet stop. It would not pay at the green loss."""
    params = _rain_params(
        total_laps=30, rain_start=10, wet_wear_slope=0.14,
        sc_periods=[(20, 20, "VSC")], vsc_loss=2.0)
    result = search_strategy(params, "VER", "MEDIUM", driver_offset_s=0.0)
    assert [s.compound for s in result.best.stints] == [
        "MEDIUM", "INTERMEDIATE", "INTERMEDIATE"]
    assert result.best.pit_laps == [10, 20]


def test_no_second_wet_stop_at_fallback_vsc_loss():
    """Same setup, but the VSC loss falls back to the safety-car number
    (16.52 s): the 15.4 s wear gain does not cover it, so no second
    wet stop."""
    params = _rain_params(
        total_laps=30, rain_start=10, wet_wear_slope=0.14,
        sc_periods=[(20, 20, "VSC")], vsc_loss=16.52)
    result = search_strategy(params, "VER", "MEDIUM", driver_offset_s=0.0)
    assert [s.compound for s in result.best.stints] == [
        "MEDIUM", "INTERMEDIATE"]
    assert result.best.pit_laps == [10]


# ---------------------------------------------------------------------------
# (c) VSC pit loss measured separately
# ---------------------------------------------------------------------------

def test_pick_vsc_pit_loss_measured():
    value, source = pick_vsc_pit_loss(
        {"vsc": {"n_stops": 10, "median_s": 6.5}}, 16.52)
    assert value == 6.5
    assert "10 VSC stops" in source


def test_pick_vsc_pit_loss_too_few_stops_falls_back():
    value, source = pick_vsc_pit_loss(
        {"vsc": {"n_stops": 3, "median_s": 6.5}}, 16.52)
    assert value == 16.52
    assert "fallback" in source and "only 3" in source


def test_pick_vsc_pit_loss_zero_median_not_credible():
    """A 0.0 s median over 10 stops is the 2-lap reference artefact,
    not a measurement: a stop always costs stationary time."""
    value, source = pick_vsc_pit_loss(
        {"vsc": {"n_stops": 10, "median_s": 0.0}}, 16.52)
    assert value == 16.52
    assert "not credible" in source


def test_pit_loss_at_uses_vsc_number_under_vsc():
    conditions = RaceConditions(
        sc_periods=[(20, 22, "SC"), (30, 31, "VSC")],
        sc_pit_loss_s=14.0,
        vsc_pit_loss_s=6.0,
    )
    assert conditions.pit_loss_at(21, 25.0) == 14.0
    assert conditions.pit_loss_at(30, 25.0) == 6.0
    assert conditions.pit_loss_at(10, 25.0) == 25.0
    assert conditions.pit_loss_for_kind("VSC") == 6.0
    assert conditions.pit_loss_for_kind("SC") == 14.0


def test_vsc_not_measurable_at_2023_dutch():
    """2023 Dutch is the only race with many VSC stops, but the 2-lap
    VSC left no clean reference lap once pit laps are excluded, so
    there are no measurable VSC stops and the fallback is labelled."""
    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    sc_loss = cond.measure_sc_pit_loss(laps)
    assert sc_loss["vsc"]["n_stops"] == 0
    assert sc_loss["vsc"]["median_s"] is None
    conditions, notes = cond.conditions_from_laps(laps)
    assert conditions.vsc_pit_loss_s == conditions.sc_pit_loss_s
    assert "fallback" in conditions.vsc_pit_loss_source
    assert any("VSC pit loss" in n for n in notes)


# ---------------------------------------------------------------------------
# (d) Wet wear slope
# ---------------------------------------------------------------------------

def test_wet_wear_slope_measured_from_wet_laps():
    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    slopes = cond.measure_wet_wear_slope(laps)
    assert "INTERMEDIATE" in slopes
    assert slopes["INTERMEDIATE"]["n_laps"] >= 100
    # About zero once the drying trend is removed (the naive regression
    # gives -0.06 s/lap: that is the drying track, not the tyres).
    assert abs(slopes["INTERMEDIATE"]["slope_s"]) < 0.05


def test_wet_wear_slope_clipped_to_zero_at_dutch():
    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    conditions, _ = cond.conditions_from_laps(laps)
    assert conditions.wet_wear_slope_raw_s < 0.0
    assert conditions.wet_wear_slope_s == 0.0
    assert "this race" in conditions.wet_wear_slope_source


def test_wet_stint_sum_uses_wet_wear_slope():
    params = _rain_params(total_laps=30, rain_start=10, wet_wear_slope=0.0,
                          wear_slope=0.5)
    # 10 laps on INTERMEDIATE at pace 90 + 8 = 98, wear 0.0: 980.0.
    # With the dry slope (0.5) it would be 980 + 0.5 * 55 = 1007.5.
    assert _stint_corrected_sum(params, "INTERMEDIATE", 10, 0.0, 10) == 980.0
    params.conditions.wet_wear_slope_s = None
    assert _stint_corrected_sum(params, "INTERMEDIATE", 10, 0.0, 10) == 1007.5
