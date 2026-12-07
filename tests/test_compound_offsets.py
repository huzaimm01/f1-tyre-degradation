"""Tests for the measured compound offsets and the 2025 Monza fix."""
import glob
from pathlib import Path

import pandas as pd
import pytest

from tyremodel import strategy as st
from tyremodel.data import load_laps_csv, load_laps_csvs

REPO = Path(__file__).resolve().parent.parent


def _synthetic_laps():
    """Laps with known compound gaps: SOFT -0.40 s, HARD -0.20 s vs
    MEDIUM, same for every driver. Six drivers, three post-pit stints
    each starting on laps 13, 19 and 25, compounds rotating so no
    driver, start lap or phase is confounded with a compound. Every
    lap in a stint's fresh window has the same fuel-corrected pace,
    so the 25th percentile recovers the stint pace exactly."""
    total_laps = 35
    rows = []
    drivers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    rotation = [
        ["SOFT", "MEDIUM", "HARD"],
        ["MEDIUM", "HARD", "SOFT"],
        ["HARD", "SOFT", "MEDIUM"],
    ]
    gap = {"SOFT": -0.40, "MEDIUM": 0.0, "HARD": -0.20}
    for i, driver in enumerate(drivers):
        driver_off = 0.2 * i
        for j, compound in enumerate(rotation[i % 3]):
            start_lap = 13 + 6 * j
            for age in range(2, 12):
                lap = start_lap + age - 1
                target = 80.0 + driver_off + gap[compound]
                rows.append({
                    "Driver": driver,
                    "LapNumber": lap,
                    "LapTime": pd.to_timedelta(target + 0.03 * (total_laps - lap), unit="s"),
                    "Stint": j + 2,
                    "Compound": compound,
                    "TyreLife": age,
                    "PitInTime": pd.NaT,
                    "PitOutTime": pd.NaT,
                    "TrackStatus": "1",
                    "IsAccurate": True,
                    "Race": "2025 Test Grand Prix",
                })
    return pd.DataFrame(rows)


def test_measure_compound_offsets_recovers_known_offsets():
    result = st.measure_compound_offsets(_synthetic_laps())
    assert result["offset_s"]["SOFT"] == pytest.approx(-0.40, abs=0.02)
    assert result["offset_s"]["MEDIUM"] == 0.0
    assert result["offset_s"]["HARD"] == pytest.approx(-0.20, abs=0.02)
    assert result["designs"]["all_stints"]["offset_s"]["SOFT"] == pytest.approx(-0.40, abs=0.02)
    assert result["designs"]["post_pit_only"]["offset_s"]["SOFT"] == pytest.approx(-0.40, abs=0.02)


def test_measure_compound_offsets_needs_both_compounds():
    laps = _synthetic_laps()
    laps = laps[laps["Compound"] != "SOFT"]
    with pytest.raises(ValueError, match="too few stints"):
        st.measure_compound_offsets(laps)


def test_shipped_offsets_match_measurement():
    """strategy_model.json carries the measured gaps (anchored so the
    MEDIUM offset keeps its fitted value): SOFT -0.26 s vs MEDIUM,
    HARD equal to MEDIUM (the measured HARD mean of -0.03 s is inside
    the design spread, so it is reported as zero)."""
    raw = load_laps_csvs(sorted(str(p) for p in (REPO / "data").glob("*.csv")))
    measured = st.measure_compound_offsets(raw)
    shipped = st.load_strategy_model(str(REPO / "results" / "strategy_model.json"))
    params = shipped["2025 Monza"]
    shipped_soft_gap = params.compound_offset_s["SOFT"] - params.compound_offset_s["MEDIUM"]
    shipped_hard_gap = params.compound_offset_s["HARD"] - params.compound_offset_s["MEDIUM"]
    assert shipped_soft_gap == pytest.approx(measured["offset_s"]["SOFT"], abs=0.02)
    assert shipped_hard_gap == pytest.approx(measured["offset_s"]["HARD"], abs=0.05)
    assert shipped_soft_gap < 0.0
    assert shipped_hard_gap == pytest.approx(0.0, abs=0.05)


def _monza_2025_params():
    models = st.load_strategy_model(str(REPO / "results" / "strategy_model.json"))
    params = models["2025 Monza"]
    laps = load_laps_csv(str(REPO / "data" / "2025-monza.csv"))
    params.total_laps = int(laps["LapNumber"].max())
    params.pit_loss_s = st.measure_pit_loss(laps)["median_s"]
    return params


def test_2025_monza_soft_fastest_when_new():
    params = _monza_2025_params()
    assert params.corrected_lap_time("SOFT", 1) < params.corrected_lap_time("MEDIUM", 1)
    assert params.corrected_lap_time("SOFT", 1) < params.corrected_lap_time("HARD", 1)


def test_2025_monza_fresh_medium_not_slower_than_old_hard():
    """The ALB artefact: with the fitted offsets a fresh MEDIUM was
    0.18 s/lap slower than a 48-lap-old HARD at 2025 Monza (wear
    clips to zero there). With the measured offsets the two price
    the same: the fresh MEDIUM is no longer slower than the old HARD."""
    params = _monza_2025_params()
    assert params.corrected_lap_time("MEDIUM", 1) <= params.corrected_lap_time("HARD", 48)


def test_2025_monza_no_degenerate_pit_to_hard():
    """The old degenerate stop was a lap-6 pit to HARD: the earliest
    legal lap, chosen only to get onto the supposedly faster HARD.
    With the measured offsets the second compound is SOFT, the
    fastest tyre, for MEDIUM and HARD starters alike, and the SOFT
    starter stays out to the latest legal lap instead."""
    params = _monza_2025_params()
    for start in ("MEDIUM", "HARD"):
        result = st.search_strategy(params, "XXX", start, 0.0)
        assert result.best.compounds == [start, "SOFT"]
    soft_start = st.search_strategy(params, "XXX", "SOFT", 0.0)
    assert soft_start.best.pit_laps == [49]


def test_leave_one_out_uses_measured_offsets():
    """The leave-one-out refit must use the measured global offsets,
    not the refit regression's compound coefficients (those carry the
    HARD-fastest fit artefact)."""
    params, _ = st.leave_one_out_params(
        "2025 Monza", data_dir=str(REPO / "data"),
        model_path=str(REPO / "results" / "strategy_model.json"))
    models = st.load_strategy_model(str(REPO / "results" / "strategy_model.json"))
    assert params.compound_offset_s == models["2025 Monza"].compound_offset_s
