"""Tests for race-pace offsets: previous-race derivation, the blend, and
the fallbacks. Uses small synthetic laps tables with known medians."""
import pandas as pd
import pytest

from tyremodel.strategy import (
    blend_pace_offsets,
    previous_race,
    previous_race_pace_offsets,
    race_pace_offsets,
)


def make_laps(rows, race):
    """rows: (driver, lap, lap_time_s, compound, tyre_life, stint)."""
    return pd.DataFrame([
        {
            "Driver": d,
            "LapNumber": lap,
            "LapTime": pd.Timedelta(seconds=t),
            "Stint": stint,
            "Compound": comp,
            "TyreLife": age,
            "PitInTime": pd.NaT,
            "PitOutTime": pd.NaT,
            "TrackStatus": "1",
            "IsAccurate": True,
            "Race": race,
        }
        for d, lap, t, comp, age, stint in rows
    ])


def test_race_pace_offsets_known_median():
    # Three drivers, 10 clean laps each, flat pace: medians are exact.
    # Fuel correction shifts every lap by 0.03 * (10 - lap), which is
    # the same for all drivers, so it cancels in the offsets.
    rows = []
    for lap in range(1, 11):
        rows.append(("AAA", lap, 80.0, "MEDIUM", lap, 1))
        rows.append(("BBB", lap, 81.0, "MEDIUM", lap, 1))
        rows.append(("CCC", lap, 82.0, "MEDIUM", lap, 1))
    offs, _ = race_pace_offsets(make_laps(rows, "Test Race"))
    assert offs == {"AAA": -1.0, "BBB": 0.0, "CCC": 1.0}


def test_previous_race_returns_none_for_season_opener():
    calendar = ["2025 Australian Grand Prix", "2025 Chinese Grand Prix"]
    assert previous_race("2025 Australian Grand Prix", calendar) is None
    assert previous_race("2025 Chinese Grand Prix", calendar) == "2025 Australian Grand Prix"


def test_previous_race_never_crosses_seasons():
    calendar = ["2024 Abu Dhabi Grand Prix", "2025 Australian Grand Prix"]
    assert previous_race("2025 Australian Grand Prix", calendar) is None
    assert previous_race("2024 Abu Dhabi Grand Prix", calendar) is None
    assert previous_race("2026 Bahrain Grand Prix", calendar) is None


def test_previous_race_pace_from_csv(tmp_path):
    # Two fake race CSVs in calendar order; the target race has no CSV
    # of its own here because the function only reads the previous race.
    prev_rows = []
    for lap in range(1, 21):
        prev_rows.append(("AAA", lap, 80.0, "MEDIUM", lap, 1))
        prev_rows.append(("BBB", lap, 82.0, "MEDIUM", lap, 1))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_laps(prev_rows, "2025 Australian Grand Prix").to_csv(
        data_dir / "2025-australian-grand-prix.csv", index=False)
    calendar = ["2025 Australian Grand Prix", "2025 Chinese Grand Prix"]
    offs, source, info = previous_race_pace_offsets(
        "2025 Chinese Grand Prix", data_dir=str(data_dir), calendar=calendar,
        offsets_path=str(tmp_path / "no-such-offsets.json"))
    assert source == "2025 Australian Grand Prix"
    assert offs == {"AAA": -1.0, "BBB": 1.0}
    assert info["n_drivers"] == 2


def test_previous_race_pace_recentred_to_mean_zero(tmp_path):
    # AAA 80, BBB 81, CCC 84: median-referenced offsets are -1, 0, +3
    # (mean +0.667). The strategy baseline is mean-referenced, so the
    # set is re-centred: -1.667, -0.667, +2.333.
    rows = []
    for lap in range(1, 21):
        rows.append(("AAA", lap, 80.0, "MEDIUM", lap, 1))
        rows.append(("BBB", lap, 81.0, "MEDIUM", lap, 1))
        rows.append(("CCC", lap, 84.0, "MEDIUM", lap, 1))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_laps(rows, "2025 Australian Grand Prix").to_csv(
        data_dir / "2025-australian-grand-prix.csv", index=False)
    calendar = ["2025 Australian Grand Prix", "2025 Chinese Grand Prix"]
    offs, source, info = previous_race_pace_offsets(
        "2025 Chinese Grand Prix", data_dir=str(data_dir), calendar=calendar,
        offsets_path=str(tmp_path / "no-such-offsets.json"))
    assert offs == {"AAA": -1.667, "BBB": -0.667, "CCC": 2.333}
    assert info["recentred_mean_s"] == pytest.approx(0.667, abs=0.001)


def test_previous_race_pace_skips_wet_previous_race(tmp_path):
    # Previous race is wet (more than 5% of laps on INTERMEDIATE), so it
    # is skipped and the race before it is used.
    wet_rows = []
    for lap in range(1, 21):
        wet_rows.append(("AAA", lap, 90.0, "INTERMEDIATE", lap, 1))
        wet_rows.append(("BBB", lap, 92.0, "INTERMEDIATE", lap, 1))
    dry_rows = []
    for lap in range(1, 21):
        dry_rows.append(("AAA", lap, 80.0, "MEDIUM", lap, 1))
        dry_rows.append(("BBB", lap, 81.0, "MEDIUM", lap, 1))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_laps(wet_rows, "2025 Chinese Grand Prix").to_csv(
        data_dir / "2025-chinese-grand-prix.csv", index=False)
    make_laps(dry_rows, "2025 Australian Grand Prix").to_csv(
        data_dir / "2025-australian-grand-prix.csv", index=False)
    calendar = ["2025 Australian Grand Prix", "2025 Chinese Grand Prix",
                "2025 Japanese Grand Prix"]
    offs, source, info = previous_race_pace_offsets(
        "2025 Japanese Grand Prix", data_dir=str(data_dir), calendar=calendar,
        offsets_path=str(tmp_path / "no-such-offsets.json"))
    assert source == "2025 Australian Grand Prix"
    assert info["skipped_wet"] == ["2025 Chinese Grand Prix"]
    assert offs == {"AAA": -0.5, "BBB": 0.5}


def test_previous_race_pace_drops_driver_with_too_few_clean_laps(tmp_path):
    # AAA runs 20 clean laps; BBB only 3 (a DNF driver's slow laps).
    rows = []
    for lap in range(1, 21):
        rows.append(("AAA", lap, 80.0, "MEDIUM", lap, 1))
    for lap in range(1, 4):
        rows.append(("BBB", lap, 85.0, "MEDIUM", lap, 1))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    make_laps(rows, "2025 Australian Grand Prix").to_csv(
        data_dir / "2025-australian-grand-prix.csv", index=False)
    calendar = ["2025 Australian Grand Prix", "2025 Chinese Grand Prix"]
    offs, source, info = previous_race_pace_offsets(
        "2025 Chinese Grand Prix", data_dir=str(data_dir), calendar=calendar,
        offsets_path=str(tmp_path / "no-such-offsets.json"))
    assert "BBB" not in offs
    assert info["dropped_few_clean_laps"] == ["BBB"]


def test_previous_race_pace_none_for_season_opener():
    offs, source, info = previous_race_pace_offsets(
        "2025 Australian Grand Prix",
        calendar=["2025 Australian Grand Prix", "2025 Chinese Grand Prix"])
    assert offs is None and source is None
    assert "season opener" in info["reason"]


def test_blend_is_half_and_half_where_both_exist():
    offs, quali_used, note = blend_pace_offsets(
        {"AAA": -1.0, "BBB": 0.0}, {"AAA": -0.5, "BBB": 0.5, "CCC": 1.0})
    # Raw blend is AAA -0.75, BBB 0.25, CCC 1.0 (mean 1/6); the blend
    # is re-centred to mean zero, so each value drops by 1/6.
    assert offs == {"AAA": -0.917, "BBB": 0.083, "CCC": 0.833}
    assert quali_used is True
    assert note == "50% qualifying + 50% previous-race pace"


def test_blend_falls_back_to_one_source():
    # Two-driver sets are already mean-zero, so re-centring is a no-op.
    offs, _, _ = blend_pace_offsets({"AAA": -1.0, "BBB": 1.0}, None)
    assert offs == {"AAA": -1.0, "BBB": 1.0}
    offs, _, _ = blend_pace_offsets(None, {"AAA": -0.5, "BBB": 0.5})
    assert offs == {"AAA": -0.5, "BBB": 0.5}


def test_blend_drops_wet_mixed_qualifying():
    # A 12.85 s spread (wet Q1 laps mixed with dry Q3 laps, as at 2023
    # Dutch) means qualifying does not measure pace: race pace only.
    offs, quali_used, note = blend_pace_offsets(
        {"AAA": -6.0, "BBB": 6.85}, {"AAA": -0.5, "BBB": 0.5})
    assert offs == {"AAA": -0.5, "BBB": 0.5}
    assert quali_used is False
    assert "spread over 3.0 s" in note
