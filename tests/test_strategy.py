"""Tests for the strategy layer: simulator, search, pit loss, offsets."""
import pandas as pd
import pytest

from tyremodel import strategy
from tyremodel.strategy import (
    DriverEntry,
    RaceParams,
    Strategy,
    StintPlan,
    measure_pit_loss,
    predict_race,
    qualifying_offsets_from_times,
    search_strategy,
    simulate,
    strategy_from_stops,
    strategy_total_time_corrected,
    wet_race_check,
)


def make_params(baseline=80.0, wear=0.05, pit_loss=25.0, total_laps=20,
                offsets=None, mae=0.5):
    return RaceParams(
        race="Test Grand Prix",
        baseline_corrected_s=baseline,
        wear_slope_raw=wear,
        wear_slope_used=max(wear, 0.0),
        clipped=wear < 0,
        compound_offset_s=offsets or {"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0},
        degradation_by_compound={"MEDIUM": wear},
        linear_mae_s=mae,
        total_laps=total_laps,
        pit_loss_s=pit_loss,
    )


def test_prediction_formula_and_fuel_inversion():
    p = make_params(baseline=80.0, wear=0.05, total_laps=20,
                    offsets={"SOFT": 0.1, "MEDIUM": 0.0, "HARD": -0.2})
    # Corrected: baseline + offset + age * slope (age 1 on first lap).
    assert p.corrected_lap_time("MEDIUM", 1) == pytest.approx(80.05)
    assert p.corrected_lap_time("SOFT", 10) == pytest.approx(80.6)
    assert p.corrected_lap_time("HARD", 5) == pytest.approx(80.05)
    # Raw: inversion adds 0.03 * laps of fuel left. Lap 1 of 20: +0.57.
    assert p.raw_lap_time("MEDIUM", 1, 1) == pytest.approx(80.05 + 0.57)
    # Last lap: no fuel left to burn, raw == corrected.
    assert p.raw_lap_time("MEDIUM", 20, 20) == pytest.approx(80.0 + 20 * 0.05)


def test_negative_wear_is_clipped_to_zero():
    p = make_params(wear=-0.03)
    assert p.clipped is True
    assert p.wear_slope_used == 0.0
    assert p.corrected_lap_time("MEDIUM", 30) == pytest.approx(80.0)


def test_simulate_charges_pit_loss_once_per_stop_and_sums_laps():
    p = make_params(total_laps=20)
    strat = strategy_from_stops("MEDIUM", [(11, "HARD")], 20)
    sim = simulate(p, "VER", strat, driver_offset_s=0.0)
    assert len(sim.laps) == 20
    pit_laps = [l for l in sim.laps if l.is_pit_lap]
    assert [l.lap for l in pit_laps] == [11]
    assert pit_laps[0].pit_loss_s == pytest.approx(25.0)
    assert pit_laps[0].compound == "HARD"
    assert sim.laps[0].tyre_age == 1 and sim.laps[9].tyre_age == 10
    assert sim.laps[9].compound == "MEDIUM"
    assert sim.laps[10].tyre_age == 1  # fresh tyre after the stop
    # Lap-by-lap total equals the analytic total (corrected + fuel + losses).
    fuel_const = 0.03 * sum(20 - lap for lap in range(1, 21))
    analytic = strategy_total_time_corrected(p, strat, 0.0) + fuel_const
    assert sim.total_time_s == pytest.approx(analytic, abs=0.05)


def test_decision_data_exposes_stay_out_pit_options_crossover():
    # Heavy wear over a 20-lap stint: fresh tyres gain a lot, so a
    # crossover must exist. (With a 10-lap stint the gain never covers
    # 25 s of pit loss, so the crossover test uses one long stint.)
    p = make_params(baseline=80.0, wear=0.5, pit_loss=25.0, total_laps=20)
    strat = strategy_from_stops("MEDIUM", [], 20)
    sim = simulate(p, "VER", strat)
    d0 = sim.decisions[0]
    assert set(d0.pit_to_s) == {"SOFT", "MEDIUM", "HARD"}
    # Staying out on a 2-lap-old tyre beats pitting for one lap alone:
    # one lap of gain (~0.5 s) cannot cover 25 s of pit loss.
    assert d0.net_gain_s < 0
    assert d0.best_pit_compound in ("SOFT", "MEDIUM", "HARD")
    # But over the rest of the stint the fresh tyre wins: crossover exists.
    # Gain at pit lap 4 is 0.5*3*17 - 25 = 0.5 > 0; at lap 3 it is not.
    assert d0.crossover_lap == 4
    assert d0.crossover_gain_s == pytest.approx(0.5)
    # No-wear case: fresh tyres never gain, so no crossover.
    p0 = make_params(baseline=80.0, wear=0.0, pit_loss=25.0, total_laps=20)
    sim0 = simulate(p0, "VER", strat)
    assert sim0.decisions[0].crossover_lap is None
    assert sim0.decisions[0].crossover_gain_s is None
    # Decisions stop at the second-to-last lap (no next lap after the last).
    assert sim.decisions[-1].lap == 19


def test_search_prefers_one_stop_when_pit_loss_dominates():
    p = make_params(baseline=80.0, wear=0.05, pit_loss=25.0, total_laps=53)
    res = search_strategy(p, "VER", "MEDIUM", 0.0)
    assert res.best.n_stops == 1
    assert res.best.is_rule_legal
    # Alternatives are sorted fastest first and include the best.
    totals = [t for _, t in res.alternatives]
    assert totals == sorted(totals)
    assert res.alternatives[0][0] is res.best
    assert res.best_total_time_s == pytest.approx(res.alternatives[0][1])
    # The best strategy's lap-by-lap total matches the search total.
    assert res.best_simulation.total_time_s == pytest.approx(res.best_total_time_s, abs=0.05)
    assert res.n_evaluated > 100


def test_search_prefers_two_stops_when_wear_is_huge():
    p = make_params(baseline=80.0, wear=1.0, pit_loss=5.0, total_laps=30)
    res = search_strategy(p, "VER", "MEDIUM", 0.0)
    assert res.best.n_stops == 2
    assert res.best.is_rule_legal


def test_search_respects_two_compound_rule():
    # Starting on SOFT with wear 0: the cheapest legal plan is one stop
    # to a different compound, never a stop back onto SOFT.
    p = make_params(baseline=80.0, wear=0.0, pit_loss=25.0, total_laps=20,
                    offsets={"SOFT": 0.0, "MEDIUM": 0.5, "HARD": 1.0})
    res = search_strategy(p, "VER", "SOFT", 0.0)
    assert res.best.n_stops == 1
    assert set(res.best.compounds) == {"SOFT", "MEDIUM"}  # cheapest other compound


def test_search_min_stint_length():
    p = make_params(total_laps=20)
    res = search_strategy(p, "VER", "MEDIUM", 0.0, min_stint=5)
    assert all(s.length >= 5 for s in res.best.stints)
    assert all(s.length >= 5 for strat, _ in res.alternatives for s in strat.stints)


def test_predict_race_ranks_by_total_time():
    p = make_params(total_laps=20)
    entries = [
        DriverEntry("VER", 1, "MEDIUM", -0.5),
        DriverEntry("NOR", 2, "MEDIUM", 0.0),
        DriverEntry("LAW", 3, "MEDIUM", 0.8),
    ]
    pred = predict_race(p, entries)
    assert [d.driver for d in pred.drivers] == ["VER", "NOR", "LAW"]
    assert [d.predicted_position for d in pred.drivers] == [1, 2, 3]


def test_measure_pit_loss_recovers_known_loss():
    # Build laps: driver runs 80 s clean laps, pits at end of lap 10.
    # In-lap 90 s, out-lap 95 s: loss = 90 + 95 - 2*80 = 25 s.
    rows = []
    for lap in range(1, 21):
        lt = 80.0
        pit_in = pd.NaT
        pit_out = pd.NaT
        if lap == 10:
            lt = 90.0
            pit_in = pd.Timedelta(seconds=1000)
        if lap == 11:
            lt = 95.0
            pit_out = pd.Timedelta(seconds=1025)
        rows.append({
            "Driver": "VER", "LapNumber": lap, "LapTime": pd.Timedelta(seconds=lt),
            "Stint": 1 if lap <= 10 else 2,
            "Compound": "MEDIUM" if lap <= 10 else "HARD",
            "TyreLife": float(lap if lap <= 10 else lap - 10),
            "PitInTime": pit_in, "PitOutTime": pit_out,
            "TrackStatus": "1", "IsAccurate": True, "Race": "Test Grand Prix",
        })
    laps = pd.DataFrame(rows)
    out = measure_pit_loss(laps)
    assert out["n_stops"] == 1
    assert out["median_s"] == pytest.approx(25.0)
    assert out["pit_in_out_median_s"] == pytest.approx(25.0)
    assert out["per_stop"][0]["driver"] == "VER"


def test_measure_pit_loss_drops_red_flag_stop():
    # Same setup as the known-loss test, plus a second stop whose out-lap
    # ran under a red flag (TrackStatus 5) with a 40-minute lap time.
    # The red-flag stop must not contaminate the median.
    rows = []
    for lap in range(1, 31):
        lt = 80.0
        pit_in = pd.NaT
        pit_out = pd.NaT
        status = "1"
        if lap == 10:
            lt = 90.0
            pit_in = pd.Timedelta(seconds=1000)
        if lap == 11:
            lt = 95.0
            pit_out = pd.Timedelta(seconds=1025)
        if lap == 20:
            lt = 90.0
            pit_in = pd.Timedelta(seconds=2000)
        if lap == 21:
            lt = 2600.0
            pit_out = pd.Timedelta(seconds=4600)
            status = "5"
        rows.append({
            "Driver": "VER", "LapNumber": lap, "LapTime": pd.Timedelta(seconds=lt),
            "Stint": 1 if lap <= 10 else (2 if lap <= 20 else 3),
            "Compound": "MEDIUM" if lap <= 10 else ("HARD" if lap <= 20 else "SOFT"),
            "TyreLife": float(lap if lap <= 10 else (lap - 10 if lap <= 20 else lap - 20)),
            "PitInTime": pit_in, "PitOutTime": pit_out,
            "TrackStatus": status, "IsAccurate": True, "Race": "Test Grand Prix",
        })
    out = measure_pit_loss(pd.DataFrame(rows))
    assert out["n_stops"] == 1
    assert out["median_s"] == pytest.approx(25.0)
    assert out["n_dropped_non_green"] == 1


def test_measure_pit_loss_empty_when_no_stops():
    rows = [{
        "Driver": "VER", "LapNumber": lap, "LapTime": pd.Timedelta(seconds=80.0),
        "Stint": 1, "Compound": "MEDIUM", "TyreLife": float(lap),
        "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
        "TrackStatus": "1", "IsAccurate": True, "Race": "Test Grand Prix",
    } for lap in range(1, 6)]
    out = measure_pit_loss(pd.DataFrame(rows))
    assert out["n_stops"] == 0
    assert out["median_s"] is None


def test_wet_race_check_flags_wet_and_bad_mae():
    rows = [{
        "Driver": "VER", "LapNumber": lap, "LapTime": pd.Timedelta(seconds=80.0),
        "Stint": 1, "Compound": "INTERMEDIATE", "TyreLife": float(lap),
        "PitInTime": pd.NaT, "PitOutTime": pd.NaT,
        "TrackStatus": "1", "IsAccurate": True, "Race": "Test Grand Prix",
    } for lap in range(1, 11)]
    wet = wet_race_check(pd.DataFrame(rows), make_params(mae=0.5))
    assert wet["is_wet"] is True
    assert wet["low_confidence"] is True
    dry_bad = wet_race_check(
        pd.DataFrame(rows).assign(Compound="MEDIUM"), make_params(mae=2.0))
    assert dry_bad["is_wet"] is False
    assert dry_bad["low_confidence"] is True  # bad MAE alone flags it
    dry_good = wet_race_check(
        pd.DataFrame(rows).assign(Compound="MEDIUM"), make_params(mae=0.5))
    assert dry_good["low_confidence"] is False


def test_qualifying_offsets_measured_against_field_mean():
    offs, mean_q = qualifying_offsets_from_times({"VER": 79.0, "NOR": 80.0, "LAW": 81.0})
    assert mean_q == pytest.approx(80.0)
    assert offs["VER"] == pytest.approx(-1.0)
    assert offs["NOR"] == pytest.approx(0.0)
    assert offs["LAW"] == pytest.approx(1.0)
    assert sum(offs.values()) == pytest.approx(0.0)


def test_strategy_describe_and_rule_legality():
    legal = Strategy([StintPlan("MEDIUM", 1, 20), StintPlan("HARD", 21, 53)])
    assert legal.is_rule_legal
    assert legal.pit_laps == [21]
    assert "MEDIUM laps 1-20" in legal.describe()
    illegal = Strategy([StintPlan("MEDIUM", 1, 20), StintPlan("MEDIUM", 21, 53)])
    assert not illegal.is_rule_legal
