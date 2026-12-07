"""Command-line entry point.

Train from tif1 (one race):
    python -m tyremodel --year 2024 --event Monza

Train from CSV files (one race per file, or a Race column with several races):
    python -m tyremodel --csv 2024-monza.csv --csv 2024-suzuka.csv

Predict with a trained model:
    python -m tyremodel predict --model-dir results --model "Linear regression" \\
        --race "2024 Monza" --compound MEDIUM --tyre-life 0 5 10 15 20
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import evaluate, features, models, persist


def parse_train_args(argv=None):
    p = argparse.ArgumentParser(description="Train lap-time models on F1 races.")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--event", default="Monza")
    p.add_argument("--csv", dest="csv_files", action="append", default=[],
                   help="CSV file of race laps; repeat for more races")
    p.add_argument("--drivers", nargs="*", help="three-letter codes; default is every driver")
    p.add_argument("--target", choices=["corrected", "raw"], default="corrected")
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def parse_predict_args(argv=None):
    p = argparse.ArgumentParser(description="Predict lap times with a trained model.")
    p.add_argument("--model-dir", default="results")
    p.add_argument("--model", default="Linear regression",
                   choices=["Mean baseline", "Linear regression", "Neural network"])
    p.add_argument("--race", required=True,
                   help="race exactly as it appeared in training (see model_meta.json)")
    p.add_argument("--compound", required=True, choices=["SOFT", "MEDIUM", "HARD"])
    p.add_argument("--tyre-life", type=int, nargs="+", required=True,
                   help="tyre ages in laps, e.g. 0 5 10 15 20")
    return p.parse_args(argv)


def train(args):
    from .data import load_laps, load_laps_csvs

    if args.csv_files:
        raw = load_laps_csvs(args.csv_files)
        race_label = " + ".join(sorted(raw["Race"].astype(str).unique()))
    else:
        raw = load_laps(args.year, args.event)
        race_label = f"{args.year} {args.event}"
    laps = features.clean_laps(raw)
    if args.drivers:
        laps = laps[laps["Driver"].isin(args.drivers)].reset_index(drop=True)
    laps = features.fuel_correct_per_race(laps)

    if laps["stint_id"].nunique() < 4:
        raise SystemExit("Fewer than four stints after cleaning; use more drivers or another race.")

    races = sorted(laps["Race"].astype(str).unique())
    train, test = features.split_by_stint(laps, seed=args.seed)
    X_train, y_train = features.make_xy(train, args.target, races=races)
    X_test, y_test = features.make_xy(test, args.target, races=races)

    fitted = {
        "Mean baseline": models.fit_mean(X_train, y_train),
        "Linear regression": models.fit_linear(X_train, y_train),
        "Neural network": models.LapTimeNet(args.seed).fit(X_train, y_train),
    }
    predictions = {name: m.predict(X_test) for name, m in fitted.items()}
    scores = {name: round(evaluate.mae(y_test, pred), 3) for name, pred in predictions.items()}
    scores_by_race = {
        name: evaluate.mae_by_race(y_test, pred, test["Race"])
        for name, pred in predictions.items()
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    evaluate.plot_predicted_vs_actual(y_test, predictions, out / "predicted_vs_actual.png")
    evaluate.plot_degradation(laps, out / "degradation_by_compound.png")
    meta = persist.save_models(out, fitted, X_train.columns, races, args.target)

    metrics = {
        "race": race_label,
        "races": races,
        "target": args.target,
        "laps_train": len(train),
        "laps_test": len(test),
        "stints_train": int(train["stint_id"].nunique()),
        "stints_test": int(test["stint_id"].nunique()),
        "mae_seconds": scores,
        "mae_seconds_by_race": scores_by_race,
        "degradation_seconds_per_lap": evaluate.degradation_rates(laps),
        "degradation_seconds_per_lap_by_race": evaluate.degradation_rates_by_race(laps),
        "model_files": meta["model_files"],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"{metrics['race']}: {len(train)} train laps, {len(test)} test laps")
    for name, score in scores.items():
        print(f"  {name:<18} MAE {score:.3f} s")
    print("  degradation (s/lap):", metrics["degradation_seconds_per_lap"])
    print(f"  models saved to {out}/ (see model_meta.json)")


def predict(args):
    predictors, meta = persist.load_models(args.model_dir)
    if args.race not in meta["races"]:
        raise SystemExit(
            f"Race {args.race!r} was not in training (trained on: "
            f"{', '.join(meta['races'])}). A race the model never saw has no "
            "baseline lap time, so it cannot predict it. Train on a CSV of "
            "that race first."
        )
    rows = pd.DataFrame({
        "TyreLife": args.tyre_life,
        "Compound": args.compound,
        "Race": args.race,
        "LapNumber": 1,
        # Dummy targets: make_xy builds a target column it never uses here.
        "lap_time_s": 0.0,
        "corrected_s": 0.0,
    })
    X, _ = features.make_xy(rows, meta["target"], races=meta["races"])
    X = X[meta["feature_columns"]]
    preds = predictors[args.model].predict(X)
    print(f"{args.model} - {args.race}, {args.compound}")
    for age, pred in zip(args.tyre_life, preds):
        print(f"  tyre age {age:>2} laps: {pred:.3f} s")


def parse_predict_race_args(argv=None):
    p = argparse.ArgumentParser(
        description="Predict a race: optimal pit stops and compounds per driver, and the finishing order.")
    p.add_argument("--race", help='race name as in strategy_model.json, e.g. "2025 Monza"')
    p.add_argument("--csv", help="CSV file of race laps; race name taken from its Race column")
    p.add_argument("--model-dir", default="results")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--backtest", action="store_true",
                   help="compare the prediction against the actual result")
    p.add_argument("--leave-one-out", action="store_true",
                   help="also predict with a linear model refit without this race")
    p.add_argument("--skeleton", action="store_true",
                   help="lap-by-lap replay showing the model's thinking at "
                        "each lap and why it makes each prediction")
    p.add_argument("--verbose", action="store_true",
                   help="with --skeleton, show every driver on every lap "
                        "instead of only the drivers with a decision")
    p.add_argument("--conditions-from-csv", action="store_true",
                   help="detect safety-car / VSC periods and rain from the "
                        "race CSV and let the prediction react to them")
    p.add_argument("--sc", default="",
                   help='safety-car / VSC periods, e.g. "20-22" or '
                        '"20-22,45-47" or "20-22:VSC". Overrides detection.')
    p.add_argument("--rain", default="",
                   help='rain from a lap, e.g. "61:light" or "61:heavy". '
                        'Light means intermediates, heavy means wets.')
    p.add_argument("--pace", choices=["blend", "race", "qualifying"],
                   default="blend",
                   help="driver pace offsets: blend (default, 50%% qualifying "
                        "+ 50%% previous-race pace), race (previous-race pace "
                        "only), or qualifying (qualifying only)")
    p.add_argument("--out", help="write the backtest JSON here")
    return p.parse_args(argv)


def _resolve_race_laps(args):
    """Return (race name, laps DataFrame) from --race or --csv."""
    from .data import load_laps_csv
    from .strategy import race_slug

    if args.csv:
        laps = load_laps_csv(args.csv)
        race = str(laps["Race"].iloc[0])
        return race, laps
    if not args.race:
        raise SystemExit("predict-race needs --race or --csv")
    path = Path(args.data_dir) / (race_slug(args.race) + ".csv")
    if not path.exists():
        raise SystemExit(f"no laps CSV for {args.race!r} at {path}")
    return args.race, load_laps_csv(path)


def _entries_for_race(laps, offsets, grid):
    """DriverEntry per driver, starting compound from each driver's first stint.

    The starting compound is known before the race (published with the
    grid), so using the actual first stint is not lookahead. Drivers who
    started on wet/intermediate tyres are skipped: the model only knows
    SOFT, MEDIUM and HARD.
    """
    from .strategy import DriverEntry, actual_race_results

    actuals, _ = actual_race_results(laps)
    entries, skipped = [], []
    for driver in sorted(actuals):
        a = actuals[driver]
        if a["start_compound"] not in ("SOFT", "MEDIUM", "HARD"):
            skipped.append((driver, a["start_compound"]))
            continue
        entries.append(DriverEntry(
            driver=driver,
            grid_position=grid.get(driver) if grid else None,
            start_compound=a["start_compound"],
            offset_s=offsets.get(driver, 0.0),
        ))
    return entries, skipped


def _print_prediction(prediction, params):
    print(f"Predicted finishing order ({prediction.race}):")
    print(f"  {'Pos':>3}  {'Drv':<4} {'Grid':>4}  {'Offset':>6}  {'Stops':>5}  "
          f"{'Lap1':>4}  {'Traffic':>7}  Strategy")
    for p in prediction.drivers:
        s = p.search.best
        print(f"  {p.predicted_position:>3}  {p.driver:<4} "
              f"{str(p.grid_position or '-'):>4}  {p.offset_s:>+6.2f}  {s.n_stops:>5}  "
              f"{p.lap1_loss_s:>4.1f}  {p.traffic_cost_total_s:>7.1f}  "
              f"{s.describe()}  ({p.predicted_total_s:.1f} s)")
    print(f"  Predicted winner: {prediction.drivers[0].driver} "
          f"({prediction.drivers[0].predicted_total_s:.1f} s)")


def _print_backtest(result):
    print("Backtest vs actual:")
    print(f"  {result['training_overlap_note']}")
    print(f"  Winner: predicted {result['predicted_winner']}, "
          f"actual {result['actual_winner']} - "
          f"{'correct' if result['winner_correct'] else 'WRONG'}")
    print(f"  Top 3: predicted {', '.join(result['predicted_top3'])}, "
          f"actual {', '.join(result['actual_top3'])} - "
          f"{result['top3_correct']}/3 correct")
    errs, time_errs, stop_errs = [], [], []
    print(f"  {'Drv':<4} {'PPos':>4} {'APos':>4}  {'Pred stops':<22} {'Act stops':<22} {'Time err':>8}")
    for r in result["rows"]:
        pred_stops = ",".join(f"{c}{l}" for c, l in zip(
            r["predicted_compounds"][1:], r["predicted_pit_laps"])) or "-"
        act_stops = ",".join(f"{c}{l}" for c, l in zip(
            r["actual_compounds"][1:], r["actual_pit_laps"])) or "-"
        terr = f"{r['total_time_error_s']:+.1f}" if r["total_time_error_s"] is not None else "-"
        print(f"  {r['driver']:<4} {r['predicted_position']:>4} "
              f"{str(r['actual_position'] or '-'):>4}  {pred_stops:<22} {act_stops:<22} {terr:>8}")
        if r["total_time_error_s"] is not None:
            time_errs.append(abs(r["total_time_error_s"]))
        if r["pit_lap_errors"]:
            errs.extend(abs(e) for e in r["pit_lap_errors"])
        stop_errs.append(abs(r["predicted_stops"] - r["actual_stops"]))
    if time_errs:
        print(f"  Mean abs total-time error (full-distance drivers): "
              f"{sum(time_errs) / len(time_errs):.1f} s over {len(time_errs)} drivers")
    if errs:
        print(f"  Mean abs pit-lap error: {sum(errs) / len(errs):.1f} laps "
              f"over {len(errs)} stops")
    print(f"  Mean abs stop-count error: {sum(stop_errs) / len(stop_errs):.2f} stops")
    cc = result.get("conditions_check") or {}
    if cc.get("safety_car"):
        for sc in cc["safety_car"]:
            print(f"  Safety car laps {sc['laps'][0]}-{sc['laps'][1]} ({sc['kind']}): "
                  f"predicted {sc['predicted_n']} drivers pitted "
                  f"({', '.join(sc['predicted_pitted']) or 'none'}), actual "
                  f"{sc['actual_n']} ({', '.join(sc['actual_pitted']) or 'none'})")
    if cc.get("rain"):
        r = cc["rain"]
        err = (f"mean abs switch-lap error {r['mean_abs_switch_lap_error']:.1f} laps"
               if r["mean_abs_switch_lap_error"] is not None else "no comparable switches")
        print(f"  Rain from lap {r['rain_start_lap']} ({r['rain_level']}, "
              f"{r['wet_compound']}): predicted {r['n_predicted_switched']} drivers "
              f"switched, actual {r['n_actual_switched']}; {err}")
        print(f"  Second wet stops: predicted "
              f"{r['n_predicted_second_wet_stops']} drivers, actual "
              f"{r['n_actual_second_wet_stops']}"
              + (f"; track dry enough for slicks from lap {r['dry_lap']}"
                 if r.get("dry_lap") is not None else ""))


def _parse_sc_periods(spec):
    """Parse --sc "20-22" / "20-22,45-47" / "20-22:VSC" into [(start, end, kind)]."""
    periods = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        kind = "SC"
        if ":" in part:
            part, kind = part.split(":", 1)
            kind = kind.strip().upper()
            if kind not in ("SC", "VSC"):
                raise SystemExit(f"--sc kind must be SC or VSC, got {kind!r}")
        try:
            start, end = (int(x) for x in part.split("-", 1))
        except ValueError:
            raise SystemExit(f"--sc period must look like 20-22, got {part!r}")
        if start > end:
            raise SystemExit(f"--sc period start after end: {part!r}")
        periods.append((start, end, kind))
    return periods


def _build_conditions(args, laps, params):
    """RaceConditions from --conditions-from-csv and/or --sc / --rain.

    Detection from the CSV is the default source. Manual --sc and
    --rain override the detected periods (a scenario: what if the
    safety car came out on lap 30, or rain started on lap 40). The
    safety-car pit loss, pace delta, and wet pace are always measured
    from the race CSV when possible, with the global medians as
    labelled fallbacks.
    """
    from . import conditions as cond

    if not args.conditions_from_csv and not args.sc and not args.rain:
        return None, []
    detected, notes = cond.conditions_from_laps(laps)
    if args.sc:
        detected.sc_periods = _parse_sc_periods(args.sc)
        notes = [n for n in notes if "safety-car pit loss" not in n
                 and "VSC pit loss" not in n and "safety-car laps run" not in n]
        if detected.sc_periods:
            sc_loss = cond.measure_sc_pit_loss(laps)
            detected.sc_pit_loss_s = (
                sc_loss["sc"]["median_s"] if sc_loss["sc"]["median_s"] is not None
                else cond.FALLBACK_SC_PIT_LOSS_S
            )
            delta = cond.measure_sc_pace_delta(laps)
            detected.sc_pace_delta_s = (
                delta if delta is not None else cond.FALLBACK_SC_PACE_DELTA_S
            )
            notes.append(
                f"safety-car periods from --sc: {detected.sc_periods}; "
                f"pit loss {detected.sc_pit_loss_s:.2f} s"
            )
    if args.rain:
        try:
            lap_s, level = args.rain.split(":", 1)
            rain_lap = int(lap_s)
            level = level.strip().lower()
            if level not in ("light", "heavy"):
                raise ValueError
        except ValueError:
            raise SystemExit('--rain must look like "61:light" or "61:heavy"')
        detected.rain_start_lap = rain_lap
        detected.rain_level = level
        detected.wet_compound = cond.wet_compound_for_level(level)
        # A manual scenario replaces the detected rain: wet to the end,
        # no drying phase carried over from detection.
        detected.rain_end_lap = None
        detected.dry_lap = None
        detected.drying_rate_s_per_lap = None
        detected.drying_rate_source = ""
        deltas = cond.measure_wet_pace_deltas(laps)
        detected.wet_delta_by_compound = {
            c: (deltas[c]["median_s"] if c in deltas else cond.FALLBACK_WET_DELTA_S[c])
            for c in cond.WET_COMPOUNDS
        }
        if detected.wet_compound in deltas:
            detected.wet_delta_s = deltas[detected.wet_compound]["median_s"]
            detected.wet_delta_source = (
                f"this race ({deltas[detected.wet_compound]['n_laps']} laps on "
                f"{detected.wet_compound})"
            )
        else:
            detected.wet_delta_s = cond.FALLBACK_WET_DELTA_S[detected.wet_compound]
            detected.wet_delta_source = "global median fallback"
        slicks, n_slicks = cond.measure_slicks_penalty(laps)
        detected.slicks_penalty_s = (
            slicks if slicks is not None else cond.FALLBACK_SLICKS_PENALTY_S
        )
        detected.slicks_penalty_source = (
            f"this race ({n_slicks} dry-tyre laps on wet laps)"
            if slicks is not None else "global median fallback"
        )
        notes = [n for n in notes if not n.startswith("rain from lap")
                 and not n.startswith("drying:") and not n.startswith("no drying:")]
        notes.append(
            f"rain from lap {rain_lap} ({level}, --rain): "
            f"{detected.wet_compound} at +{detected.wet_delta_s:.2f} s/lap "
            f"({detected.wet_delta_source})"
        )
    return detected, notes


def predict_race_cmd(args):
    from . import strategy as st

    race, laps = _resolve_race_laps(args)
    model_path = Path(args.model_dir) / "strategy_model.json"
    if not model_path.exists():
        raise SystemExit(f"no strategy model at {model_path}; train first")
    models = st.load_strategy_model(model_path)
    if race not in models:
        raise SystemExit(
            f"Race {race!r} was not in training (trained on "
            f"{len(models)} races). A race the model never saw has no "
            "baseline lap time, so it cannot predict it. Train on a CSV "
            "of that race first."
        )
    params = models[race]
    params.total_laps = int(laps["LapNumber"].max())
    pit = st.measure_pit_loss(laps)
    if pit["median_s"] is None:
        raise SystemExit(f"no pit stops measured in {race}; cannot set a pit loss")
    params.pit_loss_s = pit["median_s"]
    params.pit_loss_spread_s = pit["std_s"]
    params.pit_loss_n = pit["n_stops"]
    wet = st.wet_race_check(laps, params)

    # Driver pace offsets. Default is the blend: 50% this race's
    # qualifying (before the race, so not lookahead) and 50% the most
    # recent dry previous race's clean-lap pace (also before the race).
    # --pace race uses previous-race pace only, --pace qualifying the
    # old qualifying-only path. A season opener has no previous race
    # and falls back to qualifying; when neither source exists the old
    # in-sample fallback (this race's own clean laps) is used, flagged.
    cache = st.load_qualifying_cache(Path(args.model_dir) / "qualifying.json")
    quali_offsets, grid, quali_source = None, {}, None
    if race in cache:
        quali_offsets = cache[race]["offset_s"]
        grid = cache[race].get("grid", {})
        quali_source = "cached qualifying (results/qualifying.json)"
    else:
        try:
            year = int(race.split(" ", 1)[0])
            event = race.split(" ", 1)[1]
            best, grid = st.fetch_qualifying(year, event)
            quali_offsets, _ = st.qualifying_offsets_from_times(best)
            quali_source = "tif1 qualifying (this race, before the race: not lookahead)"
        except Exception as exc:  # noqa: BLE001 - network/tif1 failure is a fallback, not fatal
            print(f"  WARNING: qualifying unavailable ({exc})")
    race_offsets, prev_race, race_info = st.previous_race_pace_offsets(
        race, data_dir=args.data_dir,
        calendar_path=str(Path(args.model_dir) / "race_calendar.json"),
        offsets_path=str(Path(args.model_dir) / "driver_pace_offsets.json"))
    if race_offsets is not None:
        print(f"  Previous-race pace from {prev_race} "
              f"({race_info['offsets_from']}, {race_info['n_drivers']} drivers"
              + (f"; skipped wet: {', '.join(race_info['skipped_wet'])}"
                 if race_info.get("skipped_wet") else "")
              + (f"; dropped for too few clean laps: "
                 f"{', '.join(race_info['dropped_few_clean_laps'])}"
                 if race_info["dropped_few_clean_laps"] else "") + ")")
    offsets, offset_source = None, None
    if args.pace == "qualifying":
        offsets = quali_offsets
        offset_source = quali_source or "qualifying (unavailable)"
    elif args.pace == "race":
        if race_offsets is not None:
            offsets = race_offsets
            offset_source = f"previous-race pace ({prev_race})"
        elif quali_offsets is not None:
            # Season opener: no previous race, so qualifying instead.
            offsets = quali_offsets
            offset_source = (f"{race_info.get('reason', 'no previous race')}; "
                             f"qualifying instead ({quali_source})")
        else:
            offsets = None
            offset_source = "previous-race pace (unavailable)"
    else:
        offsets, _, blend_note = st.blend_pace_offsets(quali_offsets, race_offsets)
        offset_source = f"blend ({blend_note})"
        if race_offsets is not None:
            offset_source += f"; race pace from {prev_race}"
        if quali_offsets is not None:
            offset_source += f"; qualifying from {quali_source}"
    if not offsets:
        print("  WARNING: no qualifying and no previous-race pace; falling back to "
              "this race's own clean laps for pace offsets (in-sample)")
        offsets, _ = st.race_pace_offsets(laps)
        offset_source = "FALLBACK: this race's own clean laps (in-sample)"
    classification = None
    if args.backtest:
        if race in cache and cache[race].get("classification"):
            classification = cache[race]["classification"]
        else:
            try:
                year = int(race.split(" ", 1)[0])
                event = race.split(" ", 1)[1]
                classification = st.fetch_classification(year, event)
            except Exception as exc:  # noqa: BLE001
                print(f"  WARNING: classification unavailable ({exc}); "
                      "finishing positions will be missing from the backtest")

    print(f"{race}: {params.total_laps} laps, baseline {params.baseline_corrected_s:.3f} s "
          f"(fuel-corrected, MEDIUM age 0)")
    print(f"  Wear slope: raw {params.wear_slope_raw:+.4f} s/lap, "
          f"used {params.wear_slope_used:+.4f} s/lap"
          + (" (CLIPPED from negative: no measurable wear, long stints look free)" if params.clipped else ""))
    print(f"  Compound offsets: {params.compound_offset_s} "
          "(measured from fresh-tyre laps, see README)")
    print(f"  Pit loss: {pit['median_s']:.2f} s median over {pit['n_stops']} stops "
          f"(mean {pit['mean_s']:.2f}, range {pit['min_s']:.2f}-{pit['max_s']:.2f}, "
          f"std {pit['std_s']:.2f}; PitOut-PitIn median {pit['pit_in_out_median_s']:.2f} s)"
          + (f" [dropped {pit['n_dropped_non_green']} non-green stops, "
             f"{pit['n_dropped_implausible']} implausible]"
             if pit['n_dropped_non_green'] or pit['n_dropped_implausible'] else ""))
    print(f"  Lap-1 start loss: 2.65 + 0.40 s per grid slot (P1 3.1 s, "
          f"P10 6.7 s, P20 10.7 s; measured from the race CSVs, see README)")
    print(f"  Traffic: 0.5 s/lap when following within 1.0 s of a slower car "
          f"(measured, see README); a pass follows after 3 laps when "
          f"0.2 s/lap faster (estimate, not measured)")
    print(f"  Linear MAE for this race: {params.linear_mae_s:.3f} s")
    print(f"  Driver pace offsets from: {offset_source}")
    if wet["low_confidence"]:
        print("  WARNING: LOW-CONFIDENCE RACE - " + "; ".join(wet["reasons"]) +
              ". Do not present these predictions with dry-race confidence.")
    conditions, cond_notes = _build_conditions(args, laps, params)
    if conditions is not None:
        params.conditions = conditions
        print("  Race conditions:")
        if conditions.sc_periods:
            for start, end, kind in conditions.sc_periods:
                label = "Safety car" if kind == "SC" else "VSC"
                print(f"    {label} laps {start}-{end}: pit loss "
                      f"{conditions.pit_loss_for_kind(kind):.2f} s (green "
                      f"{pit['median_s']:.2f} s), laps run "
                      f"{conditions.sc_pace_delta_s:.2f} s slower")
        if conditions.rain_start_lap is not None:
            print(f"    Rain from lap {conditions.rain_start_lap} "
                  f"({conditions.rain_level}): {conditions.wet_compound} at "
                  f"+{conditions.wet_delta_s:.2f} s/lap "
                  f"({conditions.wet_delta_source}); dry tyres in the rain "
                  f"+{conditions.slicks_penalty_s:.2f} s/lap "
                  f"({conditions.slicks_penalty_source})")
            if conditions.dry_lap is not None:
                print(f"    Drying: track dry enough for slicks from lap "
                      f"{conditions.dry_lap} (rain ended lap "
                      f"{conditions.rain_end_lap})")
            if conditions.wet_wear_slope_s is not None:
                print(f"    Wet wear slope "
                      f"{conditions.wet_wear_slope_s:.4f} s/lap "
                      f"({conditions.wet_wear_slope_source})")
        if not conditions.sc_periods and conditions.rain_start_lap is None:
            print("    None detected: dry and green all race.")
        for note in cond_notes:
            if "VSC pit loss" in note:
                print(f"    NOTE: {note}")
    print("  NOTE: IN-SAMPLE BACKTEST - the linear model was trained on this race, "
          "so this is a sanity check, not a clean out-of-sample prediction.")
    entries, skipped = _entries_for_race(laps, offsets, grid)
    if skipped:
        print(f"  Skipped (started on wet tyres, model has no wet compound): "
              + ", ".join(f"{d} ({c})" for d, c in skipped))
    prediction = st.predict_race(params, entries, wet)
    _print_prediction(prediction, params)

    if args.skeleton:
        from . import skeleton as sk

        wet_note = "; ".join(wet["reasons"]) if wet["low_confidence"] else ""
        skel = sk.build_skeleton(
            prediction, params, offset_source,
            "this race's own pit stops (in-sample)", wet_note)
        if args.verbose:
            all_dec = sk.build_skeleton_verbose(prediction, params)
            print(sk.render_skeleton_verbose(skel, all_dec))
        else:
            print(sk.render_skeleton(skel))

    saved = None
    if args.backtest:
        result = st.backtest(params, entries, laps, classification, wet)
        _print_backtest(result)
        out = Path(args.out) if args.out else (
            Path(args.model_dir) / f"strategy_backtest_{st.race_slug(race)}.json")
        out.write_text(json.dumps(result, indent=2))
        saved = out
        print(f"  Backtest saved to {out}")
    if args.leave_one_out:
        loo_params, loo_info = st.leave_one_out_params(
            race, data_dir=args.data_dir, model_path=str(model_path))
        # Race conditions are facts about the race, not model
        # parameters, so the leave-one-out prediction uses the same
        # safety-car periods and rain as the in-sample one.
        loo_params.conditions = params.conditions
        # Same-circuit pit loss from other years, not this race's own stops.
        import statistics

        from .data import load_laps_csv

        circuit_slug = st.circuit_of(race).lower().replace(" ", "-")
        other_losses = []
        for path in sorted(Path(args.data_dir).glob("*.csv")):
            stem = path.stem
            if stem == st.race_slug(race):
                continue
            year, _, circ = stem.partition("-")
            if circ != circuit_slug or not year.isdigit():
                continue
            other = st.measure_pit_loss(load_laps_csv(path))
            if other["median_s"] is not None:
                other_losses.append(other["median_s"])
        if other_losses:
            loo_params.pit_loss_s = round(statistics.median(other_losses), 2)
        else:
            loo_params.pit_loss_s = params.pit_loss_s
        print("Leave-one-out (linear model refit WITHOUT this race):")
        print(f"  Baseline {loo_params.baseline_corrected_s:.3f} s "
              f"({loo_info['baseline_source']})")
        print(f"  Wear slope used {loo_params.wear_slope_used:+.4f} s/lap "
              f"({loo_info['wear_slope_source']})")
        print(f"  Compound offsets {loo_params.compound_offset_s} "
              f"({loo_info['compound_offsets_source']})")
        print(f"  Pit loss {loo_params.pit_loss_s:.2f} s "
              "(same-circuit median from other years)")
        loo_result = st.backtest(loo_params, entries, laps, classification, wet)
        loo_result["in_training"] = False
        loo_result["training_overlap_note"] = (
            "LEAVE-ONE-OUT: baseline from this race's own clean laps "
            "(practice-like, in-sample for the baseline only); wear slope "
            "refit without this race; compound offsets are the measured "
            "global ones (measured on all races, including this one); "
            "pit loss from other years at this circuit. Driver pace "
            "offsets are pre-race (qualifying and/or the previous race), "
            "so they are not fitted on the held-out race."
        )
        _print_backtest(loo_result)
        loo_out = Path(args.out).with_name(
            Path(args.out).stem + "_loo.json") if args.out else (
            Path(args.model_dir) / f"strategy_backtest_{st.race_slug(race)}_loo.json")
        loo_out.write_text(json.dumps(loo_result, indent=2))
        print(f"  Leave-one-out backtest saved to {loo_out}")
        if args.skeleton:
            from . import skeleton as sk

            loo_prediction = st.predict_race(loo_params, entries, wet)
            wet_note = "; ".join(wet["reasons"]) if wet["low_confidence"] else ""
            loo_skel = sk.build_skeleton(
                loo_prediction, loo_params, offset_source,
                "same-circuit median pit loss from other years", wet_note)
            if args.verbose:
                all_dec = sk.build_skeleton_verbose(loo_prediction, loo_params)
                print(sk.render_skeleton_verbose(loo_skel, all_dec))
            else:
                print(sk.render_skeleton(loo_skel))


def main(argv=None):
    argv = list(argv) if argv is not None else None
    import sys

    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "predict":
        predict(parse_predict_args(argv[1:]))
    elif argv and argv[0] == "predict-race":
        predict_race_cmd(parse_predict_race_args(argv[1:]))
    elif argv and argv[0] == "recalibrate":
        from .recalibrate import main as recalibrate_main

        recalibrate_main(argv[1:])
    else:
        train(parse_train_args(argv))
