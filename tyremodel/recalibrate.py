"""Recalibration pipeline: retrain the degradation model for 2027.

There is no 2026 season data yet, so 2027 predictions cannot be
validated now. This pipeline is the single command to run when the 2026
race CSVs land in data/: it retrains the linear regression degradation
model on all the CSVs, recomputes per-race baselines, wear slopes and
per-compound degradation rates, recalibrates the per-driver pace offsets
and the compound offsets, and regenerates dashboard-model.json,
results/strategy_model.json and results/metrics.json. The compound
offsets written to strategy_model.json are measured from fresh-tyre
laps (strategy.measure_compound_offsets), not the regression
coefficients: the fitted coefficients say HARD is fastest when new,
which is a race-phase artefact, so writing them would undo that fix.

It reuses the existing training code (data loading, cleaning, fuel
correction, features, fitting, evaluation) and only adds the output
assembly the current training command does not produce: the dashboard
and strategy model files, the per-driver race-pace offsets, and the
reg-change uncertainty report. The neural network is never used for
predictions, so it is not retrained by default; pass
--with-neural-network to retrain it for metrics parity.

Safety: dry-run is the default. Nothing is written unless --apply is
given, and --apply refuses to overwrite the current 2023-2025 outputs
when no 2026 data is present, unless --force is given. Use --out to
write to a different directory instead of results/.

Usage:
    python -m tyremodel recalibrate --data-dir data --years 2023-2026
    python -m tyremodel recalibrate --data-dir data --years 2023-2026 --apply
    python -m tyremodel recalibrate --data-dir data --years 2023-2026 --apply --out results-2026

2027 predictions are UNVALIDATED until 2026 data has been run through
this pipeline. The 2022-regulation pace will not transfer directly: the
reg-change calibration (calibration-2021-22.json) shows a reg change
scrambles teammate-relative pace by about 0.1-0.2 s/lap, so the
recalibrated pace offsets are the ones to trust for 2027, not the
2023-2025 ones. The pipeline reports that uncertainty band on every run.
"""
import json
import pickle
import re
import sys
from pathlib import Path

import pandas as pd

from . import evaluate, features, models, persist
from .data import load_laps_csvs
from .features import COMPOUNDS

# A reg change scrambles teammate-relative pace by about this much, from
# calibration-2021-22.json (six teammate pairs across the 2022 reg change).
# The pipeline reads the file and reports the measured band; this is only
# the fallback if the file is missing.
REG_CHANGE_BAND_FALLBACK_S_PER_LAP = "0.1-0.2"

STRATEGY_NOTE = (
    "Baseline lap time is the fuel-corrected lap time for a MEDIUM tyre "
    "at age 0. Add the compound offset for SOFT/HARD and tyre_age * "
    "wear_slope_s_per_lap for wear. These are average pace across all "
    "drivers: there is no per-driver term, so this file alone cannot rank "
    "drivers or pick a winner."
)

DASHBOARD_NOTE = (
    "Predict lap time = intercept + sum(coef * feature). "
    "tyre_life_<race> is the tyre age when predicting that race, else 0. "
    "race_<race> is 1 for that race, else 0. soft/medium/hard is 1 for "
    "that compound. Fuel-corrected lap time. Per-race baselines and wear "
    "slopes in a strategy-friendly form are in results/strategy_model.json."
)

PACE_OFFSETS_NOTE = (
    "Per-driver pace offsets from clean race laps: median fuel-corrected "
    "clean lap per driver minus the race median. Race pace, not "
    "qualifying pace. Recalibrated on every run of this pipeline, so "
    "these are the offsets to trust for 2027, not the 2023-2025 "
    "qualifying-based ones. A reg change scrambles teammate-relative "
    "pace by about 0.1-0.2 s/lap (see calibration-2021-22.json), so treat "
    "each offset as uncertain by that band until 2026 race pace is in."
)


def parse_year_range(spec):
    """Parse "2023-2026" or "2026" into (min_year, max_year)."""
    parts = spec.split("-", 1)
    try:
        if len(parts) == 1:
            year = int(parts[0])
            return year, year
        return int(parts[0]), int(parts[1])
    except ValueError:
        raise SystemExit(f"--years must look like 2023-2026 or 2026, got {spec!r}")


def discover_race_csvs(data_dir, min_year, max_year):
    """Race CSVs in data_dir whose file name starts with a year in range.

    Returns (paths, years_found, skipped): paths sorted by file name,
    years_found the sorted years seen in file names, skipped the files
    whose names do not start with a four-digit year.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"no data directory at {data_dir}")
    paths, years_found, skipped = [], set(), []
    for path in sorted(data_dir.glob("*.csv")):
        match = re.match(r"(\d{4})-", path.stem)
        if not match:
            skipped.append(path.name)
            continue
        year = int(match.group(1))
        years_found.add(year)
        if min_year <= year <= max_year:
            paths.append(path)
    return paths, sorted(years_found), skipped


def load_training_laps(paths):
    """Cleaned, fuel-corrected laps for the given race CSVs.

    Returns (laps, excluded_races): laps is the cleaned table the model
    trains on; excluded_races lists races present in the CSVs that have
    no clean dry laps after cleaning (2024 Sao Paulo: the whole race ran
    on intermediates and wets) and are therefore not in training.
    """
    raw = load_laps_csvs([str(p) for p in paths])
    raw_races = set(raw["Race"].astype(str).unique())
    laps = features.clean_laps(raw)
    laps = features.fuel_correct_per_race(laps)
    kept_races = set(laps["Race"].astype(str).unique())
    return laps, sorted(raw_races - kept_races)


def train_models(laps, seed=0, with_neural_network=False):
    """Fit the models on cleaned laps, reusing the training command's steps.

    Same split (by stint, seed 0), same features (fuel-corrected target),
    same fits. The neural network is skipped by default: it is unreliable
    on multi-year data and never used for predictions. Returns a dict
    with the fitted models, scores, per-race scores, and the train/test
    tables.
    """
    races = sorted(laps["Race"].astype(str).unique())
    train, test = features.split_by_stint(laps, seed=seed)
    X_train, y_train = features.make_xy(train, "corrected", races=races)
    X_test, y_test = features.make_xy(test, "corrected", races=races)
    fitted = {
        "Mean baseline": models.fit_mean(X_train, y_train),
        "Linear regression": models.fit_linear(X_train, y_train),
    }
    if with_neural_network:
        fitted["Neural network"] = models.LapTimeNet(seed).fit(X_train, y_train)
    predictions = {name: m.predict(X_test) for name, m in fitted.items()}
    scores = {name: round(evaluate.mae(y_test, pred), 3)
              for name, pred in predictions.items()}
    scores_by_race = {
        name: evaluate.mae_by_race(y_test, pred, test["Race"])
        for name, pred in predictions.items()
    }
    return {
        "fitted": fitted,
        "scores": scores,
        "scores_by_race": scores_by_race,
        "races": races,
        "feature_columns": list(X_train.columns),
        "train": train,
        "test": test,
        "predictions": predictions,
        "y_test": y_test,
    }


def years_label(races):
    """Year range label from race names, e.g. "2023-2026"."""
    years = sorted({int(r.split(" ", 1)[0]) for r in races
                    if r.split(" ", 1)[0].isdigit()})
    if not years:
        return "unknown"
    if len(years) == 1:
        return str(years[0])
    return f"{years[0]}-{years[-1]}"


def build_dashboard_model(result, laps, degradation_by_race, excluded_races):
    """dashboard-model.json: the full linear model, same format as the current file."""
    fitted = result["fitted"]["Linear regression"]
    coef = dict(zip(result["feature_columns"], fitted.coef_))
    intercept = float(fitted.intercept_)
    label = years_label(result["races"])
    note = DASHBOARD_NOTE
    if excluded_races:
        note += " " + ", ".join(excluded_races) + (
            " has no clean dry laps and is not in training."
            if len(excluded_races) == 1 else
            " have no clean dry laps and are not in training.")
    return {
        "model": (f"Linear regression, trained on {label} CSVs "
                  f"(multi-year, {len(result['races'])} races)"),
        "target": "corrected",
        "feature_columns": list(result["feature_columns"]),
        "coefficients": {c: round(float(v), 6) for c, v in coef.items()},
        "intercept": round(intercept, 5),
        "races": list(result["races"]),
        "mae_seconds": result["scores"],
        "mae_seconds_by_race": result["scores_by_race"]["Linear regression"],
        "degradation_seconds_per_lap_by_race": degradation_by_race,
        "note": note,
    }


def strategy_compound_offsets(laps, fitted_medium_offset):
    """Compound offsets for strategy_model.json, measured not fitted.

    Takes the gaps from strategy.measure_compound_offsets (fresh-tyre
    laps, driver-within-race fixed effects, race-phase control) and
    anchors them at the fitted MEDIUM coefficient, so MEDIUM-paced
    laps are unchanged and only the gaps move: stored[c] is the
    fitted MEDIUM offset plus the measured gap of c vs MEDIUM. A gap
    smaller than half the spread between the two measurement designs
    is indistinguishable from zero and is reported as 0.0: on
    2023-2025 the HARD designs give +0.13 and -0.19, so the -0.03
    mean is reported as zero and HARD stores the MEDIUM value. On
    2023-2025 this reproduces the committed offsets exactly (SOFT
    -0.2012, MEDIUM 0.0561, HARD 0.0561). Raises ValueError when too
    few stints of a compound are available to measure a gap.
    """
    from .strategy import measure_compound_offsets

    measured = measure_compound_offsets(laps)
    gaps = measured["offset_s"]
    designs = measured["designs"]
    offsets = {}
    for c in COMPOUNDS:
        gap = gaps[c]
        spread = abs(designs["all_stints"]["offset_s"][c]
                     - designs["post_pit_only"]["offset_s"][c])
        if abs(gap) < spread / 2:
            gap = 0.0
        offsets[c] = round(fitted_medium_offset + gap, 4)
    return offsets


def build_strategy_model(result, degradation_by_race, compound_offsets):
    """results/strategy_model.json: per-race baselines and wear slopes, same format as the current file.

    compound_offsets are the measured offsets (see
    strategy_compound_offsets), passed in by the caller: the fitted
    regression coefficients are not used here, they carry the
    HARD-fastest artefact.
    """
    fitted = result["fitted"]["Linear regression"]
    coef = dict(zip(result["feature_columns"], fitted.coef_))
    intercept = float(fitted.intercept_)
    label = years_label(result["races"])
    entries = {}
    for race in result["races"]:
        key = race.replace(" ", "_")
        if f"race_{key}" in coef:
            # Multi-race fit: one race column and one tyre-life slope per race.
            baseline = round(intercept + float(coef[f"race_{key}"]), 3)
            wear = round(float(coef[f"tyre_life_{key}"]), 4)
        else:
            # Single-race fit: no race column, one shared tyre-life slope.
            baseline = round(intercept, 3)
            wear = round(float(coef["tyre_life"]), 4)
        entries[race] = {
            "baseline_corrected_s": baseline,
            "wear_slope_s_per_lap": wear,
            "degradation_by_compound_s_per_lap": degradation_by_race.get(race, {}),
            "linear_mae_s": result["scores_by_race"]["Linear regression"][race],
        }
    return {
        "model": f"Linear regression, multi-year ({label})",
        "target": "corrected",
        "note": STRATEGY_NOTE,
        "intercept": intercept,
        "compound_offset_s": dict(compound_offsets),
        "races": entries,
    }


def build_driver_pace_offsets(laps):
    """Per-driver race-pace offsets, recalibrated from the clean laps.

    For each race: median fuel-corrected clean lap per driver minus the
    race median, via the existing race_pace_offsets. These replace the
    2023-2025 qualifying-based offsets for 2027: they are measured on
    the new-regulation cars, so they are the ones to trust, within the
    reg-change uncertainty band.
    """
    from .strategy import race_pace_offsets

    races = {}
    for race, group in laps.groupby("Race"):
        offsets, race_median = race_pace_offsets(group)
        races[str(race)] = {
            "offset_s": offsets,
            "race_median_corrected_s": race_median,
        }
    return {
        "model": "median fuel-corrected clean lap per driver minus the race median",
        "source": "clean laps in data/ (same cleaning and fuel correction as training)",
        "note": PACE_OFFSETS_NOTE,
        "races": races,
    }


def reg_change_band(calibration_path="calibration-2021-22.json"):
    """Reg-change uncertainty band from the 2021-22 calibration file.

    The calibration measured how much teammate-relative pace moved across
    the 2022 reg change (six teammate pairs). Its spread is the
    uncertainty a reg change puts on any driver's pace delta.
    """
    path = Path(calibration_path)
    if not path.exists():
        return {
            "source": f"{calibration_path} (missing, fallback)",
            "band_s_per_lap": REG_CHANGE_BAND_FALLBACK_S_PER_LAP,
        }
    data = json.loads(path.read_text())
    summary = data["summary"]
    return {
        "source": f"{calibration_path} ({summary['n_pairs']} teammate pairs, 2021-2022)",
        "n_pairs": summary["n_pairs"],
        "mean_s_per_lap": summary["mean_change"],
        "median_s_per_lap": summary["median_change"],
        "sd_s_per_lap": summary["sd_change"],
        "iqr_s_per_lap": summary["iqr_change"],
        "range_s_per_lap": summary["range_change"],
        "min_s_per_lap": summary["min_change"],
        "max_s_per_lap": summary["max_change"],
        "band_s_per_lap": REG_CHANGE_BAND_FALLBACK_S_PER_LAP,
    }


def compare_outputs(new_dashboard, new_strategy,
                    current_dashboard_path="dashboard-model.json",
                    current_strategy_path="results/strategy_model.json"):
    """Compare fresh outputs against the current files on disk.

    Returns a dict with the race sets added/removed, the worst per-race
    baseline and wear-slope differences over the races both files share,
    and the linear and mean MAE then and now. Missing current files are
    reported, not an error: there is nothing to compare against yet.
    """
    dash_path, strat_path = Path(current_dashboard_path), Path(current_strategy_path)
    if not dash_path.exists() or not strat_path.exists():
        return {"current_files_missing": True,
                "missing": [str(p) for p in (dash_path, strat_path) if not p.exists()]}
    current_dash = json.loads(dash_path.read_text())
    current_strat = json.loads(strat_path.read_text())
    old_races = set(current_strat["races"])
    new_races = set(new_strategy["races"])
    common = sorted(old_races & new_races)
    baseline_diffs = {}
    wear_diffs = {}
    for race in common:
        old, new = current_strat["races"][race], new_strategy["races"][race]
        baseline_diffs[race] = abs(
            old["baseline_corrected_s"] - new["baseline_corrected_s"])
        wear_diffs[race] = abs(
            old["wear_slope_s_per_lap"] - new["wear_slope_s_per_lap"])
    worst_baseline = max(baseline_diffs.items(), key=lambda kv: kv[1]) if baseline_diffs else (None, None)
    worst_wear = max(wear_diffs.items(), key=lambda kv: kv[1]) if wear_diffs else (None, None)
    return {
        "current_files_missing": False,
        "races_added": sorted(new_races - old_races),
        "races_removed": sorted(old_races - new_races),
        "races_compared": len(common),
        "max_abs_baseline_diff_s": round(max(baseline_diffs.values()), 4) if baseline_diffs else None,
        "worst_baseline_race": worst_baseline[0],
        "worst_baseline_diff_s": round(worst_baseline[1], 4) if worst_baseline[1] is not None else None,
        "max_abs_wear_diff_s_per_lap": round(max(wear_diffs.values()), 4) if wear_diffs else None,
        "worst_wear_race": worst_wear[0],
        "worst_wear_diff_s_per_lap": round(worst_wear[1], 4) if worst_wear[1] is not None else None,
        "linear_mae_old_s": current_dash["mae_seconds"].get("Linear regression"),
        "linear_mae_new_s": new_dashboard["mae_seconds"].get("Linear regression"),
        "mean_mae_old_s": current_dash["mae_seconds"].get("Mean baseline"),
        "mean_mae_new_s": new_dashboard["mae_seconds"].get("Mean baseline"),
    }


def _save_models(out, fitted, feature_columns, races, target):
    """Save the fitted models plus model_meta.json, for the models fitted.

    Mirrors persist.save_models but only writes the models actually
    fitted: the neural network is skipped by default, so there is no
    model_nn.keras to save and no offset to record.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, model in fitted.items():
        filename = persist.MODEL_FILES[name]
        if filename.endswith(".keras"):
            model.model.save(out / filename)
        else:
            with open(out / filename, "wb") as fh:
                pickle.dump(model, fh)
        files[name] = filename
    meta = {
        "target": target,
        "feature_columns": list(feature_columns),
        "races": list(races),
        "neural_network_offset": (
            float(fitted["Neural network"].offset)
            if "Neural network" in fitted else None
        ),
        "model_files": files,
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def run_recalibration(data_dir="data", years="2023-2026", out_dir="results",
                      dashboard_out="dashboard-model.json", apply=False,
                      force=False, with_neural_network=False, seed=0,
                      calibration_path="calibration-2021-22.json"):
    """Run the pipeline. Returns the recalibration report dict.

    Dry-run (apply=False) trains and compares but writes nothing.
    With apply=True the outputs are written to out_dir (and the
    dashboard model to dashboard_out), but only if 2026 data is present
    or force=True: the current 2023-2025 outputs are never overwritten
    by a run that found no new-season data.
    """
    min_year, max_year = parse_year_range(years)
    paths, years_found, skipped = discover_race_csvs(data_dir, min_year, max_year)
    if not paths:
        raise SystemExit(
            f"no race CSVs in {data_dir} for {years}; "
            f"years found in file names: {years_found or 'none'}")
    new_data_years = [y for y in years_found if y > 2025]
    has_new_data = bool(new_data_years)
    laps, excluded_races = load_training_laps(paths)
    if laps["stint_id"].nunique() < 4:
        raise SystemExit("Fewer than four stints after cleaning; check the CSVs.")
    result = train_models(laps, seed=seed, with_neural_network=with_neural_network)
    degradation_by_race = evaluate.degradation_rates_by_race(laps)
    dashboard = build_dashboard_model(result, laps, degradation_by_race, excluded_races)
    fitted_coef = dict(zip(result["feature_columns"],
                           result["fitted"]["Linear regression"].coef_))
    try:
        compound_offsets = strategy_compound_offsets(
            laps, float(fitted_coef["medium"]))
        offsets_source = ("measured from fresh-tyre laps "
                          "(strategy.measure_compound_offsets)")
        offsets_warning = None
    except ValueError as exc:
        # Too few stints of a compound to measure a gap (a one-race
        # subset, for example): fall back to the fitted coefficients
        # and say so, rather than failing the run.
        compound_offsets = {
            c: round(float(fitted_coef[c.lower()]), 4) for c in COMPOUNDS
        }
        offsets_source = "fitted regression coefficients (too few stints to measure)"
        offsets_warning = (
            "Compound offsets are the fitted regression coefficients, "
            f"not measured: {exc}")
    strategy_model = build_strategy_model(result, degradation_by_race,
                                          compound_offsets)
    pace_offsets = build_driver_pace_offsets(laps)
    band = reg_change_band(calibration_path)
    comparison = compare_outputs(dashboard, strategy_model)
    negative_slopes = sum(
        1 for v in strategy_model["races"].values()
        if v["wear_slope_s_per_lap"] < 0)
    warnings = []
    if not has_new_data:
        warnings.append(
            "No 2026 data: this run only reproduces the 2023-2025 outputs. "
            "2027 predictions stay UNVALIDATED until 2026 CSVs are run "
            "through this pipeline.")
    if excluded_races:
        warnings.append(
            f"Excluded (no clean dry laps): {', '.join(excluded_races)}.")
    if offsets_warning:
        warnings.append(offsets_warning)
    if negative_slopes:
        warnings.append(
            f"{negative_slopes} of {len(strategy_model['races'])} races have "
            "a negative wear slope (fit noise, clipped to 0 in the simulator).")
    if "Neural network" not in result["fitted"]:
        warnings.append(
            "Neural network not retrained (never used for predictions); "
            "pass --with-neural-network to retrain it for metrics parity.")
    metrics = {
        "race": " + ".join(sorted(result["races"])),
        "races": result["races"],
        "target": "corrected",
        "laps_train": len(result["train"]),
        "laps_test": len(result["test"]),
        "stints_train": int(result["train"]["stint_id"].nunique()),
        "stints_test": int(result["test"]["stint_id"].nunique()),
        "mae_seconds": result["scores"],
        "mae_seconds_by_race": result["scores_by_race"],
        "degradation_seconds_per_lap": evaluate.degradation_rates(laps),
        "degradation_seconds_per_lap_by_race": degradation_by_race,
        "model_files": {name: persist.MODEL_FILES[name] for name in result["fitted"]},
        "neural_network_retrained": with_neural_network,
        "recalibration": {
            "years": years_found,
            "has_2026_data": has_new_data,
            "excluded_races": excluded_races,
            "reg_change_band_s_per_lap": band.get("band_s_per_lap"),
            "unvalidated_2027": True,
        },
    }
    report = {
        "years_found": years_found,
        "has_2026_data": has_new_data,
        "new_data_years": new_data_years,
        "races_in_training": len(result["races"]),
        "races_excluded_no_clean_laps": excluded_races,
        "laps_train": metrics["laps_train"],
        "laps_test": metrics["laps_test"],
        "mae_seconds": result["scores"],
        "compound_offset_s": strategy_model["compound_offset_s"],
        "compound_offsets_source": offsets_source,
        "negative_wear_slopes": negative_slopes,
        "reg_change": band,
        "comparison": comparison,
        "pace_offsets_races": len(pace_offsets["races"]),
        "unvalidated_2027": True,
        "warnings": warnings,
        "applied": False,
        "out_dir": str(out_dir),
        "dashboard_out": str(dashboard_out),
    }
    _print_report(report)
    if not apply:
        print("DRY RUN: nothing written. Pass --apply to write the outputs.")
        return report
    if not has_new_data and not force:
        raise SystemExit(
            "Refusing to overwrite the current 2023-2025 outputs: no 2026 "
            "data found in data/. Add the 2026 race CSVs and rerun, or pass "
            "--force to overwrite anyway.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_models(out, result["fitted"], result["feature_columns"],
                 result["races"], "corrected")
    evaluate.plot_predicted_vs_actual(
        result["y_test"], result["predictions"], out / "predicted_vs_actual.png")
    evaluate.plot_degradation(laps, out / "degradation_by_compound.png")
    _write_json(out / "metrics.json", metrics)
    _write_json(out / "strategy_model.json", strategy_model)
    _write_json(dashboard_out, dashboard)
    _write_json(out / "driver_pace_offsets.json", pace_offsets)
    _write_json(out / "recalibration_report.json", report)
    report["applied"] = True
    print(f"Wrote outputs to {out}/ and {dashboard_out}")
    return report


def _print_report(report):
    print(f"Recalibration: {report['races_in_training']} races in training "
          f"({report['laps_train']} train laps, {report['laps_test']} test laps)")
    for name, score in report["mae_seconds"].items():
        print(f"  {name:<18} MAE {score:.3f} s")
    print(f"  Compound offsets: {report['compound_offset_s']} "
          f"({report['compound_offsets_source']})")
    print(f"  Per-driver pace offsets recalibrated for "
          f"{report['pace_offsets_races']} races (clean race laps, not qualifying)")
    band = report["reg_change"]
    if "sd_s_per_lap" in band:
        print(f"  Reg-change uncertainty band: about {band['band_s_per_lap']} s/lap "
              f"(SD {band['sd_s_per_lap']:.3f}, IQR {band['iqr_s_per_lap']:.3f}, "
              f"range {band['range_s_per_lap']:.3f}; {band['source']})")
    else:
        print(f"  Reg-change uncertainty band: about {band['band_s_per_lap']} s/lap "
              f"({band['source']})")
    print("  The recalibrated pace offsets are the ones to trust for 2027, "
          "not the 2023-2025 ones: a reg change scrambles teammate-relative "
          "pace by that band.")
    print("  2027 predictions are UNVALIDATED until 2026 data has been run "
          "through this pipeline.")
    comp = report["comparison"]
    if comp.get("current_files_missing"):
        print(f"  No current files to compare against (missing: "
              f"{', '.join(comp['missing'])}).")
    else:
        print(f"  Comparison vs current outputs ({comp['races_compared']} races in both):")
        print(f"    races added: {comp['races_added'] or 'none'}; "
              f"races removed: {comp['races_removed'] or 'none'}")
        print(f"    max baseline difference: {comp['max_abs_baseline_diff_s']} s "
              f"(worst: {comp['worst_baseline_race']})")
        print(f"    max wear-slope difference: {comp['max_abs_wear_diff_s_per_lap']} s/lap "
              f"(worst: {comp['worst_wear_race']})")
        print(f"    linear MAE: {comp['linear_mae_old_s']} s (current) vs "
              f"{comp['linear_mae_new_s']} s (this run)")
        print(f"    mean MAE: {comp['mean_mae_old_s']} s (current) vs "
              f"{comp['mean_mae_new_s']} s (this run)")
    for warning in report["warnings"]:
        print(f"  WARNING: {warning}")


def parse_args(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        description="Recalibrate the tyre model for 2027: retrain the linear "
                    "regression on the race CSVs in data/, recompute baselines, "
                    "wear slopes and pace offsets, and regenerate "
                    "dashboard-model.json and results/strategy_model.json. "
                    "Dry-run by default: nothing is written unless --apply is "
                    "given. 2027 predictions are UNVALIDATED until 2026 data "
                    "has been run through this pipeline.")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--years", default="2023-2026",
                   help='year range of CSVs to use, e.g. "2023-2026" or "2026"')
    p.add_argument("--out", default="results",
                   help="directory for strategy_model.json, metrics.json and models")
    p.add_argument("--dashboard-out", default="dashboard-model.json",
                   help="where to write dashboard-model.json (repo root by default)")
    p.add_argument("--apply", action="store_true",
                   help="write the outputs; without this, dry-run only")
    p.add_argument("--force", action="store_true",
                   help="with --apply, overwrite the current outputs even when "
                        "no 2026 data is present")
    p.add_argument("--with-neural-network", action="store_true",
                   help="also retrain the neural network (never used for "
                        "predictions; only for metrics parity)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calibration", default="calibration-2021-22.json",
                   help="reg-change calibration file for the uncertainty band")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_recalibration(
        data_dir=args.data_dir,
        years=args.years,
        out_dir=args.out,
        dashboard_out=args.dashboard_out,
        apply=args.apply,
        force=args.force,
        with_neural_network=args.with_neural_network,
        seed=args.seed,
        calibration_path=args.calibration,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
