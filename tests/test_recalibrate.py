"""Tests for the recalibration pipeline (tyremodel/recalibrate.py)."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tyremodel.recalibrate import (
    build_driver_pace_offsets,
    discover_race_csvs,
    parse_year_range,
    reg_change_band,
    run_recalibration,
)
from tyremodel.strategy import load_strategy_model

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
MONZA = ["2023-monza.csv", "2024-monza.csv", "2025-monza.csv"]


def _hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _copy_monza(tmp_path, years=(2023, 2024, 2025)):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for year in years:
        shutil.copy(DATA / f"{year}-monza.csv", data_dir / f"{year}-monza.csv")
    return data_dir


def _fake_2026_race(data_dir):
    """A 2026 race CSV made from the 2025 Monza laps, renamed throughout."""
    text = (DATA / "2025-monza.csv").read_text()
    text = text.replace("2025 Monza", "2026 Monza")
    (data_dir / "2026-monza.csv").write_text(text)


def test_parse_year_range():
    assert parse_year_range("2023-2026") == (2023, 2026)
    assert parse_year_range("2026") == (2026, 2026)
    with pytest.raises(SystemExit):
        parse_year_range("soon")


def test_discover_race_csvs_year_filter(tmp_path):
    data_dir = _copy_monza(tmp_path)
    paths, years_found, skipped = discover_race_csvs(data_dir, 2024, 2024)
    assert [p.name for p in paths] == ["2024-monza.csv"]
    assert years_found == [2023, 2024, 2025]
    assert skipped == []


def test_reg_change_band():
    band = reg_change_band(REPO / "calibration-2021-22.json")
    assert band["n_pairs"] == 6
    assert band["sd_s_per_lap"] == 0.192
    assert band["iqr_s_per_lap"] == 0.1436
    assert band["band_s_per_lap"] == "0.1-0.2"


def test_dry_run_reproduces_current_outputs(tmp_path):
    """Dry-run on 2023-2025 must reproduce the committed outputs.

    Baselines, wear slopes and MAEs match the current files; the
    compound offsets are the measured ones in strategy_model.json,
    not the fitted regression coefficients.
    """
    before = {
        name: _hash(REPO / name)
        for name in ("dashboard-model.json", "results/strategy_model.json",
                     "results/metrics.json")
    }
    out_dir = tmp_path / "results"
    dash_out = tmp_path / "dashboard-model.json"
    report = run_recalibration(data_dir=str(DATA), years="2023-2025",
                               out_dir=str(out_dir),
                               dashboard_out=str(dash_out))
    assert report["races_in_training"] == 69
    assert report["mae_seconds"]["Linear regression"] == 0.885
    assert report["mae_seconds"]["Mean baseline"] == 9.102
    assert report["compound_offset_s"] == {"SOFT": -0.2012, "MEDIUM": 0.0561,
                                           "HARD": 0.0561}
    assert report["compound_offsets_source"].startswith("measured")
    committed = json.loads((REPO / "results/strategy_model.json").read_text())
    assert report["compound_offset_s"] == committed["compound_offset_s"]
    comp = report["comparison"]
    assert comp["current_files_missing"] is False
    assert comp["races_added"] == []
    assert comp["races_removed"] == []
    assert comp["races_compared"] == 69
    assert comp["max_abs_baseline_diff_s"] <= 0.001
    assert comp["max_abs_wear_diff_s_per_lap"] <= 0.001
    assert comp["linear_mae_old_s"] == comp["linear_mae_new_s"] == 0.885
    assert comp["mean_mae_old_s"] == comp["mean_mae_new_s"] == 9.102
    assert report["applied"] is False
    assert report["unvalidated_2027"] is True
    # Dry-run wrote nothing, and the current files are untouched.
    assert not out_dir.exists()
    assert not dash_out.exists()
    for name, digest in before.items():
        assert _hash(REPO / name) == digest


def test_apply_writes_measured_compound_offsets(tmp_path):
    """--apply --force writes the measured offsets, not the fitted ones.

    The fitted regression coefficients say HARD is fastest when new;
    the measured gaps say SOFT is. The written strategy_model.json
    must carry the measured gaps (anchored at the fitted MEDIUM
    coefficient), matching measure_compound_offsets on the same laps.
    """
    from tyremodel.recalibrate import load_training_laps
    from tyremodel.strategy import measure_compound_offsets

    data_dir = _copy_monza(tmp_path)
    out_dir = tmp_path / "results"
    dash_out = tmp_path / "dashboard-model.json"
    report = run_recalibration(data_dir=str(data_dir), years="2023-2025",
                               out_dir=str(out_dir), dashboard_out=str(dash_out),
                               apply=True, force=True)
    assert report["applied"] is True
    assert report["compound_offsets_source"].startswith("measured")
    laps, _ = load_training_laps(
        [str(p) for p in sorted(data_dir.glob("*.csv"))])
    measured = measure_compound_offsets(laps)
    strat = json.loads((out_dir / "strategy_model.json").read_text())
    written = strat["compound_offset_s"]
    # The written gaps are the measured gaps under the documented
    # convention: a gap smaller than half the spread between the two
    # measurement designs is reported as zero (on these three races
    # the HARD gap is inside its spread, so it stores as MEDIUM).
    designs = measured["designs"]
    for compound in ("SOFT", "HARD"):
        gap = measured["offset_s"][compound]
        spread = abs(designs["all_stints"]["offset_s"][compound]
                     - designs["post_pit_only"]["offset_s"][compound])
        adopted = 0.0 if abs(gap) < spread / 2 else gap
        assert written[compound] - written["MEDIUM"] == pytest.approx(
            adopted, abs=0.02)
    assert written["SOFT"] < written["MEDIUM"]
    assert written["SOFT"] < written["HARD"]
    # The fitted coefficients in the dashboard file differ: the
    # strategy file must not just copy them.
    dash = json.loads(dash_out.read_text())
    fitted = {c: round(dash["coefficients"][c.lower()], 4)
              for c in ("SOFT", "MEDIUM", "HARD")}
    assert written != fitted


def test_no_2026_csvs_graceful(tmp_path):
    """A data/ with no 2026 CSVs is a normal dry-run, not an error."""
    report = run_recalibration(data_dir=str(DATA), years="2023-2026",
                               out_dir=str(tmp_path / "results"),
                               dashboard_out=str(tmp_path / "dashboard-model.json"))
    assert report["has_2026_data"] is False
    assert report["years_found"] == [2023, 2024, 2025]
    assert report["new_data_years"] == []
    assert any("No 2026 data" in w for w in report["warnings"])
    assert report["applied"] is False


def test_apply_without_2026_refuses(tmp_path):
    """--apply with no 2026 data refuses to overwrite the current outputs."""
    out_dir = tmp_path / "results"
    dash_out = tmp_path / "dashboard-model.json"
    with pytest.raises(SystemExit, match="no 2026 data"):
        run_recalibration(data_dir=str(DATA), years="2023-2026",
                          out_dir=str(out_dir), dashboard_out=str(dash_out),
                          apply=True)
    assert not out_dir.exists()
    assert not dash_out.exists()


def test_apply_with_force_writes_outputs(tmp_path):
    """--apply --force on three Monza races writes every output file."""
    data_dir = _copy_monza(tmp_path)
    out_dir = tmp_path / "results"
    dash_out = tmp_path / "dashboard-model.json"
    report = run_recalibration(data_dir=str(data_dir), years="2023-2025",
                               out_dir=str(out_dir), dashboard_out=str(dash_out),
                               apply=True, force=True)
    assert report["applied"] is True
    assert report["races_in_training"] == 3
    for name in ("metrics.json", "strategy_model.json",
                 "driver_pace_offsets.json", "recalibration_report.json",
                 "model_linear.pkl", "model_mean.pkl", "model_meta.json",
                 "predicted_vs_actual.png", "degradation_by_compound.png"):
        assert (out_dir / name).exists(), name
    assert dash_out.exists()
    # The strategy model loads and covers the three races.
    models = load_strategy_model(out_dir / "strategy_model.json")
    assert sorted(models) == ["2023 Monza", "2024 Monza", "2025 Monza"]
    # Dashboard and strategy files agree: baseline = intercept + race coef.
    dash = json.loads(dash_out.read_text())
    strat = json.loads((out_dir / "strategy_model.json").read_text())
    for race, entry in strat["races"].items():
        key = race.replace(" ", "_")
        expect = round(strat["intercept"] + dash["coefficients"][f"race_{key}"], 3)
        assert entry["baseline_corrected_s"] == expect
        assert entry["wear_slope_s_per_lap"] == round(
            dash["coefficients"][f"tyre_life_{key}"], 4)
    assert dash["mae_seconds"]["Linear regression"] == (
        json.loads((out_dir / "metrics.json").read_text())
        ["mae_seconds"]["Linear regression"])
    # Pace offsets: one entry per race, offsets centred near zero.
    pace = json.loads((out_dir / "driver_pace_offsets.json").read_text())
    assert sorted(pace["races"]) == ["2023 Monza", "2024 Monza", "2025 Monza"]
    offsets = pace["races"]["2025 Monza"]["offset_s"]
    assert "VER" in offsets
    assert abs(sum(offsets.values()) / len(offsets)) < 0.5
    # The saved report flags 2027 as unvalidated and names the band.
    saved = json.loads((out_dir / "recalibration_report.json").read_text())
    assert saved["unvalidated_2027"] is True
    assert saved["reg_change"]["band_s_per_lap"] == "0.1-0.2"


def test_apply_with_2026_data_writes_without_force(tmp_path):
    """A 2026 CSV present is enough for --apply; no --force needed."""
    data_dir = _copy_monza(tmp_path)
    _fake_2026_race(data_dir)
    out_dir = tmp_path / "results"
    dash_out = tmp_path / "dashboard-model.json"
    report = run_recalibration(data_dir=str(data_dir), years="2023-2026",
                               out_dir=str(out_dir), dashboard_out=str(dash_out),
                               apply=True)
    assert report["applied"] is True
    assert report["has_2026_data"] is True
    assert report["new_data_years"] == [2026]
    assert report["races_in_training"] == 4
    models = load_strategy_model(out_dir / "strategy_model.json")
    assert "2026 Monza" in models
    dash = json.loads(dash_out.read_text())
    assert "2026 Monza" in dash["races"]


def test_year_filter_limits_training(tmp_path):
    data_dir = _copy_monza(tmp_path)
    report = run_recalibration(data_dir=str(data_dir), years="2024-2024",
                               out_dir=str(tmp_path / "results"),
                               dashboard_out=str(tmp_path / "dash.json"))
    assert report["races_in_training"] == 1
    assert report["years_found"] == [2023, 2024, 2025]
    # One Monza race has too few fresh SOFT stints to measure a gap,
    # so the offsets fall back to the fitted coefficients and say so.
    assert report["compound_offsets_source"].startswith("fitted")
    assert any("fitted regression coefficients" in w
               for w in report["warnings"])


def test_driver_pace_offsets_from_clean_laps(tmp_path):
    data_dir = _copy_monza(tmp_path, years=(2025,))
    from tyremodel.recalibrate import load_training_laps

    laps, excluded = load_training_laps(
        [str(p) for p in sorted(data_dir.glob("*.csv"))])
    assert excluded == []
    pace = build_driver_pace_offsets(laps)
    offsets = pace["races"]["2025 Monza"]["offset_s"]
    assert offsets["VER"] < offsets["LAW"]  # winner faster than last place
    assert "2027" in pace["note"] and "0.1-0.2" in pace["note"]
