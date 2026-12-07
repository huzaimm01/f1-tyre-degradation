"""Tests for race conditions: safety car / VSC and rain reactivity."""
import pandas as pd
import pytest

from tyremodel import conditions as cond
from tyremodel.conditions import RaceConditions
from tyremodel.strategy import (
    RaceParams,
    load_strategy_model,
    search_strategy,
    simulate,
    strategy_from_stops,
)
from tyremodel.skeleton import build_skeleton
from tyremodel.data import load_laps_csv


def _synthetic_laps():
    """Small laps table: 3 drivers, 10 laps, green except laps 5-6 (SC)."""
    rows = []
    for driver in ("VER", "NOR", "LEC"):
        for lap in range(1, 11):
            rows.append({
                "Driver": driver, "LapNumber": lap,
                "LapTime": pd.Timedelta(seconds=90.0 + lap * 0.1),
                "Stint": 1, "Compound": "MEDIUM", "TyreLife": float(lap),
                "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
                "TrackStatus": "4" if lap in (5, 6) else "1",
                "IsAccurate": True, "Race": "Test GP",
            })
    return pd.DataFrame(rows)


def _params_with_conditions():
    params = RaceParams(
        race="Test GP",
        baseline_corrected_s=90.0,
        wear_slope_raw=0.05,
        wear_slope_used=0.05,
        clipped=False,
        compound_offset_s={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.18},
        degradation_by_compound={},
        linear_mae_s=0.5,
        total_laps=20,
        pit_loss_s=25.0,
    )
    params.conditions = RaceConditions(
        sc_periods=[(5, 6, "SC")],
        sc_pit_loss_s=11.75,
        sc_pace_delta_s=35.0,
    )
    return params


def test_status_flags():
    assert cond.is_sc("4") and cond.is_sc("124")
    assert cond.is_vsc("5") and cond.is_vsc("514")
    assert cond.is_green("1")
    assert not cond.is_green("12")
    assert not cond.is_sc("1") and not cond.is_sc("5")


def test_detect_events_synthetic():
    events = cond.detect_events(_synthetic_laps())
    assert events["sc_periods"] == [(5, 6, "SC")]
    assert events["rain_start_lap"] is None
    assert events["rain_level"] is None


def test_detect_events_real_singapore():
    laps = load_laps_csv("data/2023-singapore-grand-prix.csv")
    events = cond.detect_events(laps)
    assert events["sc_periods"] == [(20, 22, "SC")]
    assert events["rain_start_lap"] is None


def test_detect_events_real_dutch_rain():
    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    events = cond.detect_events(laps)
    # Rain at the start (laps 2-10) and again at the end (61-72); the
    # strategy-relevant onset is the one that runs to the end.
    assert events["rain_start_lap"] == 61
    assert events["rain_level"] == "light"
    assert (16, 21, "SC") in events["sc_periods"]
    assert (65, 66, "SC") in events["sc_periods"]


def test_sc_pit_loss_measured_below_green():
    laps = load_laps_csv("data/2023-singapore-grand-prix.csv")
    sc = cond.measure_sc_pit_loss(laps)
    assert sc["sc"]["n_stops"] >= 1
    assert sc["sc"]["median_s"] is not None
    assert sc["sc"]["median_s"] < 25.0  # safety-car stops are cheaper than green stops


def test_pit_loss_at_uses_sc_loss_inside_period():
    params = _params_with_conditions()
    assert params.pit_loss_at(5) == 11.75
    assert params.pit_loss_at(6) == 11.75
    assert params.pit_loss_at(4) == 25.0
    assert params.pit_loss_at(7) == 25.0


def test_sc_pace_delta_applies_only_in_period():
    params = _params_with_conditions()
    assert params.sc_pace_delta_at(5) == 35.0
    assert params.sc_pace_delta_at(4) == 0.0
    assert params.sc_pace_delta_at(7) == 0.0


def test_rain_switch_in_search():
    params = RaceParams(
        race="Test GP",
        baseline_corrected_s=90.0,
        wear_slope_raw=0.05,
        wear_slope_used=0.05,
        clipped=False,
        compound_offset_s={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.18},
        degradation_by_compound={},
        linear_mae_s=0.5,
        total_laps=20,
        pit_loss_s=25.0,
    )
    params.conditions = RaceConditions(
        rain_start_lap=12,
        rain_level="light",
        wet_compound="INTERMEDIATE",
        wet_delta_s=8.0,
        wet_delta_source="test",
        slicks_penalty_s=15.0,
        slicks_penalty_source="test",
    )
    result = search_strategy(params, "VER", "MEDIUM", driver_offset_s=0.0)
    assert result.best.compounds[-1] == "INTERMEDIATE"
    assert result.best.pit_laps[-1] == 12
    # No dry stint runs past the rain start.
    for stint in result.best.stints:
        if stint.compound in ("SOFT", "MEDIUM", "HARD"):
            assert stint.end_lap < 12


def test_rain_switch_heavy_uses_wet():
    params = RaceParams(
        race="Test GP",
        baseline_corrected_s=90.0,
        wear_slope_raw=0.05,
        wear_slope_used=0.05,
        clipped=False,
        compound_offset_s={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.18},
        degradation_by_compound={},
        linear_mae_s=0.5,
        total_laps=20,
        pit_loss_s=25.0,
    )
    params.conditions = RaceConditions(
        rain_start_lap=12,
        rain_level="heavy",
        wet_compound="WET",
        wet_delta_s=15.0,
        wet_delta_source="test",
        slicks_penalty_s=20.0,
        slicks_penalty_source="test",
    )
    result = search_strategy(params, "VER", "MEDIUM", driver_offset_s=0.0)
    assert result.best.compounds[-1] == "WET"
    assert result.best.pit_laps[-1] == 12


def test_sc_pit_changes_the_search():
    """A stop that loses under green can win under the safety car."""
    params = _params_with_conditions()
    # A strategy that pits on lap 6 (inside the SC period) must be
    # cheaper than the same stop on a green lap, by the pit-loss gap.
    strat_sc = strategy_from_stops("MEDIUM", [(6, "HARD")], 20)
    strat_green = strategy_from_stops("MEDIUM", [(4, "HARD")], 20)
    from tyremodel.strategy import strategy_total_time_corrected
    t_sc = strategy_total_time_corrected(params, strat_sc, 0.0)
    t_green = strategy_total_time_corrected(params, strat_green, 0.0)
    # The SC stop saves 25.0 - 11.75 = 13.25 s of pit loss; the wear
    # difference between pitting on lap 4 vs lap 6 is small, so the
    # SC stop must be cheaper overall.
    assert t_sc < t_green


def test_simulate_charges_sc_pit_loss():
    params = _params_with_conditions()
    strat = strategy_from_stops("MEDIUM", [(6, "HARD")], 20)
    sim = simulate(params, "VER", strat, 0.0)
    pit_laps = [l for l in sim.laps if l.is_pit_lap]
    assert len(pit_laps) == 1
    assert pit_laps[0].pit_loss_s == 11.75
    # SC laps carry the pace delta.
    sc_lap = [l for l in sim.laps if l.lap == 5][0]
    green_lap = [l for l in sim.laps if l.lap == 4][0]
    assert sc_lap.raw_s - green_lap.raw_s > 30.0


def test_skeleton_shows_sc_pit_call():
    params = _params_with_conditions()
    from tyremodel.strategy import DriverEntry, predict_race

    entries = [DriverEntry("VER", 1, "MEDIUM", -0.5)]
    prediction = predict_race(params, entries)
    skel = build_skeleton(prediction, params, "test", "test")
    text = "\n".join(
        (skel.condition_notes.get(b.lap, "") for b in skel.lap_blocks)
    )
    assert "SAFETY CAR laps 5-6" in text
    assert "11.75" in text
    # Any SC pit call names the reduced pit loss in its reason.
    for block in skel.lap_blocks:
        for d in block.drivers:
            if d.is_sc_pit:
                assert "safety car" in d.reason.lower()
                assert "11.75" in d.reason


def test_skeleton_shows_rain_switch():
    params = RaceParams(
        race="Test GP",
        baseline_corrected_s=90.0,
        wear_slope_raw=0.05,
        wear_slope_used=0.05,
        clipped=False,
        compound_offset_s={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.18},
        degradation_by_compound={},
        linear_mae_s=0.5,
        total_laps=20,
        pit_loss_s=25.0,
    )
    params.conditions = RaceConditions(
        rain_start_lap=12,
        rain_level="light",
        wet_compound="INTERMEDIATE",
        wet_delta_s=8.0,
        wet_delta_source="test",
        slicks_penalty_s=15.0,
        slicks_penalty_source="test",
    )
    from tyremodel.strategy import DriverEntry, predict_race

    entries = [DriverEntry("VER", 1, "MEDIUM", -0.5)]
    prediction = predict_race(params, entries)
    skel = build_skeleton(prediction, params, "test", "test")
    assert 12 in skel.condition_notes
    assert "RAIN" in skel.condition_notes[12]
    assert "INTERMEDIATE" in skel.condition_notes[12]
    rain_reasons = [
        d.reason for block in skel.lap_blocks for d in block.drivers
        if d.is_rain_switch
    ]
    assert rain_reasons, "expected a rain-switch decision in the skeleton"
    assert "Rain starts lap 12" in rain_reasons[0]
    assert "INTERMEDIATE" in rain_reasons[0]


def test_red_flag_laps_excluded_from_actual_total():
    from tyremodel.strategy import actual_race_results

    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    actuals, _ = actual_race_results(laps)
    ver = actuals["VER"]
    # The 2023 Dutch GP was red-flagged: one lap is 2625 s. It is
    # suspension time, not racing time, so it must not be in the total.
    assert ver["red_flag_laps"] >= 1
    assert ver["red_flag_time_s"] > 2000
    assert ver["total_time_s"] is not None
    assert ver["total_time_s"] < 6500  # racing time only, no suspension


def test_rain_switch_check_uses_onset_not_first_wet_stint():
    """The rain check compares the switch at the modelled onset (lap 61
    at 2023 Dutch), not the first wet stint of the race (lap 2-5)."""
    from tyremodel.strategy import backtest, load_strategy_model, measure_pit_loss
    from tyremodel.conditions import conditions_from_laps

    laps = load_laps_csv("data/2023-dutch-grand-prix.csv")
    models = load_strategy_model("results/strategy_model.json")
    params = models["2023 Dutch Grand Prix"]
    params.total_laps = int(laps["LapNumber"].max())
    pit = measure_pit_loss(laps)
    params.pit_loss_s = pit["median_s"]
    cond, _ = conditions_from_laps(laps)
    params.conditions = cond
    assert cond.rain_start_lap == 61
    from tyremodel.strategy import DriverEntry
    from tyremodel.cli import _entries_for_race
    import json

    cache = json.load(open("results/qualifying.json"))
    offsets = cache["2023 Dutch Grand Prix"]["offset_s"]
    grid = cache["2023 Dutch Grand Prix"].get("grid", {})
    entries, _ = _entries_for_race(laps, offsets, grid)
    result = backtest(params, entries, laps, cache["2023 Dutch Grand Prix"]["classification"])
    rain = result["conditions_check"]["rain"]
    # The switch error is measured against the lap-61 switch, so it
    # must be small (the model switches at lap 61); against the first
    # wet stint (lap 2-5) it would be ~46 laps.
    assert rain["mean_abs_switch_lap_error"] is not None
    assert rain["mean_abs_switch_lap_error"] < 5.0
    assert rain["n_predicted_switched"] >= 15
