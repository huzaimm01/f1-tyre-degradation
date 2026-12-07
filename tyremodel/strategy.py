"""Race strategy layer: predict pit stops, compounds and a winner.

This sits on top of the linear tyre-degradation model in
``results/strategy_model.json`` (NOT the neural network: the NN is
unreliable on multi-year data and must never be used for predictions).

Prediction formula (verified exactly against ``dashboard-model.json``:
baseline = intercept + the race's coefficient, wear slope = the race's
``tyre_life_<race>`` coefficient, zero mismatches across all 69 races)::

    corrected_s = baseline_corrected_s
                + compound_offset_s[compound]
                + tyre_age * wear_slope_s_per_lap
                + driver_offset_s

where ``tyre_age`` follows the ``TyreLife`` convention the model was
trained on: 1 on the first lap of a stint, +1 each lap. ``driver_offset_s``
is a per-driver pace offset (qualifying, see below); the degradation model
itself has no driver term, so without an offset every driver is identical.

Fuel: the model predicts FUEL-CORRECTED lap times
(``corrected_s = lap_time_s - 0.03 * (total_laps - lap_number)``).
A race simulation needs raw lap times, so the correction is inverted::

    raw_s = corrected_s + 0.03 * (total_laps - lap_number)

No raw model is retrained: the inversion is the exact inverse of the
correction applied in training, so it is consistent by construction.
Note the fuel term summed over a whole race is a constant independent of
strategy, so it never changes which strategy wins; it only matters for
comparing predicted total race times against actual ones.

Degradation rate: the simulator uses the race's shared ``wear_slope``,
clipped at a floor of 0. The per-compound rates in
``degradation_by_compound_s_per_lap`` are fitted separately (a straight
polyfit per compound), are noisier (SOFT especially, few laps), are
missing for compounds a race never ran, and would break the coherence of
the single regression that produced the baseline and the compound
offsets. They are reported as diagnostics only. A negative wear slope is
fit noise (tyres appearing to get faster with age), not real behaviour:
clipping it to 0 means the model says "no measurable wear", which makes
long stints look free and pushes the search towards the minimum legal
number of stops. That is reported, not hidden: see ``clipped`` on
``RaceParams`` and the backtest output.

Compound offsets are measured from fresh-tyre laps, not taken from
the training regression (see ``measure_compound_offsets``). The
regression's fitted offsets say HARD is ~0.18 s/lap FASTER than
MEDIUM when new, which is backwards: they come from a collinear
regression, and the gap is a race-phase artefact (fresh HARD laps
run later in the race, on an evolved track). The measured gaps put
SOFT fastest when new (-0.26 s vs MEDIUM) and HARD equal to MEDIUM:
the two measurement designs give HARD +0.13 and -0.19, whose mean
is -0.03, indistinguishable from zero given the design spread, so
HARD is set equal to MEDIUM rather than faster. The leave-one-out
refit uses the same measured offsets: they come from all 69 races,
so they are not out-of-sample for the held-out race, and the
backtest says so.

Pit loss: measured from the race CSVs (see ``measure_pit_loss``).
Driver pace offsets: a 50/50 blend of qualifying and the most recent
dry previous race's clean-lap pace (see ``blend_pace_offsets`` and
``previous_race_pace_offsets``), with qualifying dropped when its
spread shows a wet/mixed session. The blend is labelled wherever it
is used, so the skeleton mode can say where the pace number came from.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .conditions import WET_COMPOUNDS, RaceConditions
from .features import COMPOUNDS, FUEL_SECONDS_PER_LAP

# A dry race must use at least two different compounds. The search only
# considers rule-legal strategies.
MIN_STINT_LAPS = 5
# Wet stints can be shorter: a wet stop is often reactive (safety car,
# rain intensifying) rather than planned. At 2023 Dutch the second wet
# stops followed a 3-lap wet stint (inters from lap 61, fresh inters
# at lap 64), so the wet-phase minimum is 3 laps.
WET_MIN_STINT_LAPS = 3
# Wear is never allowed to be negative in the simulator: a negative slope
# is fit noise, and using it would reward infinitely long stints.
WEAR_FLOOR_S_PER_LAP = 0.0
# Races whose linear MAE is this bad are flagged low-confidence even if the
# lap data looks dry (drying-track races keep a bad fit on their dry laps).
LOW_CONFIDENCE_MAE_S = 1.5
# Lap-1 start loss and traffic (measured from the race CSVs, see the
# "Track position" section below and the README). A standing start costs
# every driver time on lap 1, more so further back on the grid.
LAP1_LOSS_INTERCEPT_S = 2.65
LAP1_LOSS_PER_GRID_S = 0.40
LAP1_LOSS_NO_GRID_S = 6.9
# A driver within this gap of the car ahead is following in dirty air.
TRAFFIC_GAP_S = 1.0
# Lap-time cost of following a slower car within TRAFFIC_GAP_S.
TRAFFIC_COST_S_PER_LAP = 0.5
# Pass rule (estimate, not measured): a driver at least this much faster
# per lap than the car ahead passes it after this many laps behind the
# same car; from that lap the traffic cost is waived and the gap closes
# at the pace advantage.
TRAFFIC_PASS_LAPS = 3
TRAFFIC_PASS_PACE_GAP_S = 0.2
# How far ahead of a pit the undercut is judged. Ten laps: a rival
# who pits a few laps after you rejoins behind you on your fresh
# tyres, which is the undercut working, so the window has to cover
# their stop too, not just the laps before it.
UNDERCUT_WINDOW_LAPS = 10
# Traffic-aware re-rank: only the analytic-best this many candidates
# per driver are re-priced against the field. The traffic delta is a
# few seconds, so the traffic-aware best is inside the analytic top 30
# whenever it differs at all.
TRAFFIC_RERANK_TOP_N = 30


@dataclass
class RaceParams:
    """Everything the simulator needs for one race."""

    race: str
    baseline_corrected_s: float
    wear_slope_raw: float
    wear_slope_used: float
    clipped: bool
    compound_offset_s: dict
    degradation_by_compound: dict
    linear_mae_s: float
    total_laps: int
    pit_loss_s: float | None = None
    pit_loss_spread_s: float | None = None
    pit_loss_n: int = 0
    in_training: bool = True
    conditions: RaceConditions | None = None

    def pit_loss_at(self, lap):
        """Pit loss for a stop whose pit lap is `lap`.

        Under a safety car or VSC the stop costs the safety-car pit
        loss, not the green one. Every other lap costs the green pit
        loss. No conditions means every lap costs the green pit loss.
        """
        if self.conditions is not None:
            return self.conditions.pit_loss_at(lap, self.pit_loss_s or 0.0)
        return self.pit_loss_s or 0.0

    def sc_pace_delta_at(self, lap):
        """Extra lap time for a lap run under a safety car or VSC.

        Same for every driver, so it never changes which strategy wins;
        it only keeps predicted total times comparable. 0 without
        conditions or outside a safety-car period.
        """
        if self.conditions is not None and self.conditions.is_sc_lap(lap):
            return self.conditions.sc_pace_delta_s
        return 0.0

    def corrected_lap_time(self, compound, tyre_age, driver_offset_s=0.0, lap_number=None):
        """Fuel-corrected lap time for one lap (linear-model formula).

        A wet compound (INTERMEDIATE/WET) is not in the dry regression:
        its pace is the baseline plus the measured wet pace penalty
        (from RaceConditions), with the same wear slope. A dry compound
        on a wet lap (lap_number at or after the rain start) runs at
        the measured slicks-in-the-rain penalty instead of its dry
        offset: slicks in the rain are far slower than intermediates,
        which is why the rain switch is forced. A wet compound without
        conditions raises: the search must not build wet stints
        without a wet pace number. Without a lap number, a dry
        compound is priced as a dry lap (callers that know the lap
        must pass it).
        """
        if compound in WET_COMPOUNDS:
            if self.conditions is None or self.conditions.wet_delta_s is None:
                raise ValueError(
                    f"no wet pace for {compound}: set conditions with a "
                    "measured wet delta first"
                )
            return (
                self.baseline_corrected_s
                + self.conditions.wet_delta_s
                + tyre_age * self.wear_slope_used
                + driver_offset_s
            )
        if (
            lap_number is not None
            and self.conditions is not None
            and self.conditions.is_wet_lap(lap_number)
            and self.conditions.slicks_penalty_s is not None
        ):
            return (
                self.baseline_corrected_s
                + self.conditions.slicks_penalty_s
                + tyre_age * self.wear_slope_used
                + driver_offset_s
            )
        return (
            self.baseline_corrected_s
            + self.compound_offset_s[compound]
            + tyre_age * self.wear_slope_used
            + driver_offset_s
        )

    def raw_lap_time(self, compound, tyre_age, lap_number, driver_offset_s=0.0):
        """Raw lap time: corrected prediction with the fuel correction inverted."""
        corrected = self.corrected_lap_time(compound, tyre_age, driver_offset_s, lap_number)
        return corrected + FUEL_SECONDS_PER_LAP * (self.total_laps - lap_number)


def load_strategy_model(path="results/strategy_model.json"):
    """Load strategy_model.json into {race name: RaceParams}.

    ``total_laps`` and ``pit_loss_s`` are not in the file; they are filled
    in by the caller (from the race CSV) or left unset.
    """
    data = json.loads(Path(path).read_text())
    out = {}
    for race, v in data["races"].items():
        raw_slope = float(v["wear_slope_s_per_lap"])
        used = max(raw_slope, WEAR_FLOOR_S_PER_LAP)
        out[race] = RaceParams(
            race=race,
            baseline_corrected_s=float(v["baseline_corrected_s"]),
            wear_slope_raw=raw_slope,
            wear_slope_used=used,
            clipped=used != raw_slope,
            compound_offset_s={c: float(x) for c, x in data["compound_offset_s"].items()},
            degradation_by_compound={c: float(x) for c, x in v.get("degradation_by_compound_s_per_lap", {}).items()},
            linear_mae_s=float(v["linear_mae_s"]),
            total_laps=0,
        )
    return out


# ---------------------------------------------------------------------------
# Pit loss
# ---------------------------------------------------------------------------

def measure_pit_loss(laps):
    """Pit loss for one race, measured from its laps table.

    Method: for each pit stop, pit loss = (in-lap time + out-lap time) -
    2 * the driver's median clean lap time within 8 laps of the stop
    (falling back to their whole-race median clean lap). The in-lap is
    slow from pit entry, the out-lap from pit exit plus the stationary
    stop, so in+out versus two normal laps is the time lost by pitting
    instead of staying out. The median across stops is the race's pit
    loss: it is robust to the occasional slow stop or safety-car stop,
    whose losses show up in the spread.

    Cross-check: PitOutTime - PitInTime (pit entry to pit exit) is also
    reported. It measures the same thing a different way and should agree
    within ~1 s; if it does not, the in+out number is suspect.

    Stops are only counted when both the in-lap and the out-lap ran under
    green track status. A stop under a safety car, VSC, or red flag has a
    meaningless in/out lap time (a red-flag stop can look like a 40-minute
    pit loss), so those stops are dropped and counted in
    ``n_dropped_non_green``. Losses outside 5-90 s are also dropped as
    implausible (a real pit loss is ~15-40 s at any circuit) and counted
    in ``n_dropped_implausible``.
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    losses, inouts, per_stop = [], [], []
    n_dropped_non_green = 0
    n_dropped_implausible = 0
    for driver, g in df.groupby("Driver"):
        g = g.sort_values("LapNumber")
        clean = g[
            g["PitInTime"].isna()
            & g["PitOutTime"].isna()
            & (g["TrackStatus"].astype(str) == "1")
            & (g["IsAccurate"].fillna(False).astype(bool))
            & g["lt"].notna()
        ]
        if len(clean) == 0:
            continue
        for _, row in g[g["PitInTime"].notna()].iterrows():
            if pd.isna(row["lt"]):
                continue
            out_rows = g[g["LapNumber"] == row["LapNumber"] + 1]
            if len(out_rows) == 0 or pd.isna(out_rows.iloc[0]["lt"]):
                continue
            out_row = out_rows.iloc[0]
            if str(row["TrackStatus"]) != "1" or str(out_row["TrackStatus"]) != "1":
                n_dropped_non_green += 1
                continue
            near = clean[
                (clean["LapNumber"] >= row["LapNumber"] - 8)
                & (clean["LapNumber"] <= row["LapNumber"] + 8)
            ]
            ref = near["lt"].median() if len(near) >= 3 else clean["lt"].median()
            loss = float(row["lt"] + out_row["lt"] - 2 * ref)
            if not 5.0 <= loss <= 90.0:
                n_dropped_implausible += 1
                continue
            losses.append(loss)
            per_stop.append({"driver": driver, "in_lap": int(row["LapNumber"]), "pit_loss_s": round(loss, 2)})
            if pd.notna(row["PitInTime"]) and pd.notna(out_row["PitOutTime"]):
                inouts.append(float((out_row["PitOutTime"] - row["PitInTime"]).total_seconds()))
    if not losses:
        return {"n_stops": 0, "median_s": None, "mean_s": None,
                "min_s": None, "max_s": None, "std_s": None,
                "pit_in_out_median_s": None, "per_stop": [],
                "n_dropped_non_green": n_dropped_non_green,
                "n_dropped_implausible": n_dropped_implausible}
    arr = np.array(losses)
    return {
        "n_stops": len(losses),
        "median_s": round(float(np.median(arr)), 2),
        "mean_s": round(float(np.mean(arr)), 2),
        "min_s": round(float(np.min(arr)), 2),
        "max_s": round(float(np.max(arr)), 2),
        "std_s": round(float(np.std(arr)), 2),
        "pit_in_out_median_s": round(float(np.median(inouts)), 2) if inouts else None,
        "per_stop": per_stop,
        "n_dropped_non_green": n_dropped_non_green,
        "n_dropped_implausible": n_dropped_implausible,
    }


# ---------------------------------------------------------------------------
# Compound pace offsets, measured from fresh-tyre laps
# ---------------------------------------------------------------------------

# A stint's fresh pace is measured over these tyre ages. Age 1 is
# the out-lap, which cleaning already drops, so a stint's first clean
# lap is usually age 2. Ages 2-11 give enough laps per stint for a
# stable low quantile.
COMPOUND_MEASURE_AGE_MIN = 2
COMPOUND_MEASURE_AGE_MAX = 11


def _fit_compound_gaps(stints):
    """Regress stint fresh pace on compound dummies (MEDIUM reference)
    with driver-within-race fixed effects and deciles of the absolute
    stint start lap as a race-phase control. Only (Race, Driver)
    groups that ran more than one compound contribute. Returns
    (offsets, standard errors, contributing stints) with MEDIUM 0.0."""
    d = stints[stints.groupby("grp")["Compound"].transform("nunique") > 1]
    n_groups = int(d["grp"].nunique())
    X = pd.DataFrame({
        "soft": (d["Compound"] == "SOFT").astype(float).values,
        "hard": (d["Compound"] == "HARD").astype(float).values,
    })
    phase = pd.get_dummies(
        pd.qcut(d["start_lap"], 10, labels=False, duplicates="drop"),
        prefix="ph", drop_first=True, dtype=float,
    )
    for c in phase.columns:
        X[c] = phase[c].values
    Xd = X - X.groupby(d["grp"].values).transform("mean")
    yd = pd.Series(d["pace_s"].values).groupby(
        d["grp"].values).transform(lambda s: s - s.mean()).values
    Xv = Xd.values
    beta, *_ = np.linalg.lstsq(Xv, yd, rcond=None)
    resid = yd - Xv @ beta
    dof = len(yd) - n_groups - Xv.shape[1]
    s2 = float(resid @ resid) / max(dof, 1)
    cov = s2 * np.linalg.pinv(Xv.T @ Xv)
    se = np.sqrt(np.diag(cov))
    cols = list(X.columns)
    return (
        {"SOFT": round(float(beta[cols.index("soft")]), 4),
         "MEDIUM": 0.0,
         "HARD": round(float(beta[cols.index("hard")]), 4)},
        {"SOFT": round(float(se[cols.index("soft")]), 4),
         "HARD": round(float(se[cols.index("hard")]), 4)},
        int(len(d)),
    )


def measure_compound_offsets(laps):
    """New-tyre pace gaps per compound, measured from fresh-tyre laps.

    For each stint, fresh pace is the 25th percentile of its
    fuel-corrected clean laps at tyre age 2-11: a low quantile, not
    the mean or the single best lap. The mean prices the traffic SOFT
    stints run in, not the tyre; the single best lap is a noisy
    extreme. The 25th percentile is the typical clean-air lap of the
    stint.

    The gaps are fitted twice, and the adopted values are the mean of
    the two fits, because the two designs bracket the race-start
    selection effect in opposite directions. The all-stints fit
    includes race-start stints (pack racing on cold tyres, where
    SOFT and HARD starters are disproportionately midfield and
    backmarker cars in traffic), which makes both look slower. The
    post-pit-only fit excludes the race start, which makes both look
    faster (post-pit stints run on a spread field). Neither design is
    unbiased alone; their mean is the central estimate. On 2023-2025
    the two fits give SOFT -0.14 / -0.37 and HARD +0.13 / -0.19,
    so the adopted gaps are SOFT -0.26 and HARD -0.03. The HARD mean
    is far inside the design spread (about 0.15 s), so it is
    indistinguishable from zero and is reported as 0.00 in
    strategy_model.json: the data does not support a HARD gap either
    way, and a zero gap is what removes the old artefact of a fresh
    MEDIUM pricing slower than an old HARD.

    Each fit regresses stint fresh pace on compound dummies (MEDIUM
    as reference) with driver-within-race fixed effects, plus deciles
    of the absolute stint start lap as a race-phase control (fuel
    load and track evolution depend on laps run). Only (Race, Driver)
    groups that ran more than one compound contribute: a group with
    one compound has no within-group contrast.

    Why this is needed: the unadjusted comparison says HARD is
    fastest when new, which is a race-phase artefact. Fresh HARD
    laps run at mean lap fraction 0.47 against 0.32 for MEDIUM, and
    best-lap pace improves about 1.7 s over a race as the track
    rubbers in, so the later-starting HARD looks faster.

    Returns {"offset_s": {SOFT, MEDIUM, HARD} adopted gaps in seconds
    vs MEDIUM, "se_s": {SOFT, HARD} standard errors of the post-pit
    fit, "designs": {"all_stints": {...}, "post_pit_only": {...}}
    the two fits, "n_stints": int, "n_by_compound": {compound:
    stints}}. MEDIUM is 0.0 by construction: only the gaps are
    identified. Raises ValueError when too few stints of a compound
    are available to identify a gap. Per-race offsets are not
    attempted: most races have under 10 fresh SOFT laps, so a
    per-race gap is noise.
    """
    from .features import clean_laps, fuel_correct_per_race

    clean = fuel_correct_per_race(clean_laps(laps))
    win = clean[
        clean["TyreLife"].between(COMPOUND_MEASURE_AGE_MIN, COMPOUND_MEASURE_AGE_MAX)
    ].copy()
    rows = []
    for (race, driver, stint), g in win.groupby(["Race", "Driver", "Stint"]):
        start_lap = int(g["LapNumber"].min()) - (int(g["TyreLife"].min()) - 1)
        rows.append({
            "Race": race,
            "Driver": driver,
            "Stint": int(stint),
            "Compound": str(g["Compound"].iloc[0]),
            "pace_s": float(g["corrected_s"].quantile(0.25)),
            "start_lap": start_lap,
        })
    stints = pd.DataFrame(rows)
    counts = stints["Compound"].value_counts().to_dict()
    if counts.get("SOFT", 0) < 5 or counts.get("HARD", 0) < 5:
        raise ValueError(
            "too few stints to measure compound offsets: "
            f"{counts} (need at least 5 SOFT and 5 HARD)"
        )
    stints["grp"] = stints["Race"].astype(str) + "|" + stints["Driver"].astype(str)
    all_fit, _, n_all = _fit_compound_gaps(stints)
    post_fit, post_se, n_post = _fit_compound_gaps(stints[stints["Stint"] > 1])
    adopted = {
        c: round((all_fit[c] + post_fit[c]) / 2, 4) for c in COMPOUNDS
    }
    adopted["MEDIUM"] = 0.0
    return {
        "offset_s": adopted,
        "se_s": post_se,
        "designs": {
            "all_stints": {"offset_s": all_fit, "n_stints": n_all},
            "post_pit_only": {"offset_s": post_fit, "n_stints": n_post},
        },
        "n_stints": int(len(stints)),
        "n_by_compound": {c: int(counts.get(c, 0)) for c in COMPOUNDS},
    }


# ---------------------------------------------------------------------------
# Wet-race flag
# ---------------------------------------------------------------------------

def wet_race_check(laps, params=None):
    """Flag a wet/mixed race from its laps (and, if given, its linear MAE).

    A race is wet if more than 5% of its laps ran on intermediate/wet
    tyres or under non-green track status. A race is low-confidence if
    its linear MAE is above LOW_CONFIDENCE_MAE_S even when the laps look
    dry (drying-track races: the dry laps that remain come from a track
    whose grip is changing, so one wear slope does not hold).
    """
    total = len(laps)
    wet_tyres = int((~laps["Compound"].isin(COMPOUNDS)).sum()) if total else 0
    non_green = int((laps["TrackStatus"].astype(str) != "1").sum()) if total else 0
    wet_share = max(wet_tyres, non_green) / total if total else 0.0
    mae = params.linear_mae_s if params is not None else None
    is_wet = wet_share > 0.05
    low_confidence = is_wet or (mae is not None and mae > LOW_CONFIDENCE_MAE_S)
    reasons = []
    if wet_tyres:
        reasons.append(f"{wet_tyres} laps on wet/intermediate tyres")
    if non_green:
        reasons.append(f"{non_green} laps under non-green track status")
    if mae is not None and mae > LOW_CONFIDENCE_MAE_S:
        reasons.append(f"linear MAE {mae:.3f} s > {LOW_CONFIDENCE_MAE_S} s")
    return {
        "is_wet": is_wet,
        "low_confidence": low_confidence,
        "wet_share": round(wet_share, 3),
        "linear_mae_s": mae,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Driver pace offsets
# ---------------------------------------------------------------------------

def qualifying_offsets_from_times(best_quali_s):
    """Pace offset per driver from best qualifying times.

    offset = driver's best quali lap - mean best quali lap of the field.
    The race baseline is the average pace across all drivers, so the
    offset is measured against the field mean, not against pole: a
    midfield driver gets an offset near 0, pole gets a negative one
    (faster than average). Best lap is the fastest of Q1/Q2/Q3 the
    driver set, so a driver eliminated in Q1 is still measured on the
    lap they actually set.

    Limits, stated plainly: qualifying pace is not race pace. A quali
    lap is a single flying lap on low fuel with fresh tyres; race pace
    compresses the field (fuel, tyre management, traffic), so raw quali
    offsets overstate the gaps between drivers. A driver in traffic is
    slower than their offset, a rookie's quali may not reflect their
    race pace, and a driver who had a bad quali (crash, traffic, deleted
    lap) gets an offset that flatters or punishes them wrongly. No
    shrinkage is applied: the offsets are used as measured and the
    backtest shows what that costs.
    """
    mean_q = float(np.mean(list(best_quali_s.values())))
    return {d: round(t - mean_q, 3) for d, t in best_quali_s.items()}, round(mean_q, 3)


def race_pace_offsets(laps):
    """Fallback offsets from a race's own clean laps.

    Median fuel-corrected clean lap per driver minus the race median.
    Only used when qualifying is unavailable (e.g. no network for tif1).
    This uses the race itself, so it is NOT usable for a genuine
    pre-race prediction of that race; for a future race, use the
    previous race's clean pace instead.
    """
    from .features import clean_laps, fuel_correct_per_race

    clean = fuel_correct_per_race(clean_laps(laps))
    med = clean.groupby("Driver")["corrected_s"].median()
    race_med = float(med.median())
    return {d: round(float(v) - race_med, 3) for d, v in med.items()}, race_med


# ---------------------------------------------------------------------------
# Race-pace offsets: the previous race's clean pace
# ---------------------------------------------------------------------------

# A previous race counts as dry for pace purposes when at most this
# share of its laps ran on intermediate/wet tyres. Yellow-flag laps do
# not count: a few yellows do not corrupt the clean-lap median, while
# a wet race does (2023 Dutch: SAR +12.58 s from a handful of slow
# laps before crashing out). The wet_race_check threshold is the same
# 5%, but it also counts non-green laps; pace uses wet tyres only.
PACE_WET_TYRE_SHARE_MAX = 0.05
# A driver needs at least this many clean laps in the previous race
# for a usable median. Below it the median is one or two laps (a DNF
# driver's slow laps before retiring) and the driver falls back to
# qualifying instead.
PACE_MIN_CLEAN_LAPS = 10
# Qualifying is a 50/50 blend with race pace by default (see
# blend_pace_offsets). A dry qualifying spread is 1.5-2.6 s on record;
# a spread above this means the best-of-Q1/Q2/Q3 laps mix wet and dry
# sessions (2023 Dutch: 12.85 s, Q1 wet and Q3 dry), so qualifying is
# dropped and race pace is used alone.
QUALI_SPREAD_GUARD_S = 3.0
BLEND_QUALI_WEIGHT = 0.5


def load_race_calendar(path="results/race_calendar.json"):
    """Chronological race order from race_calendar.json, or [] if missing.

    The file is generated from the fastf1 event schedules and committed
    like qualifying.json, so finding the previous race needs no network.
    A race not in the file (e.g. a future season) has no previous race.
    """
    p = Path(path)
    if not p.exists():
        return []
    return list(json.loads(p.read_text()).get("order", []))


def previous_race(race, calendar):
    """The previous race in the same season, or None.

    None for a season opener (no previous race that season) and for a
    race not in the calendar. The previous season's last race is never
    used: winter team moves make it stale, and the first race of a
    season falls back to qualifying instead.
    """
    if race not in calendar:
        return None
    i = calendar.index(race)
    if i == 0:
        return None
    prev = calendar[i - 1]
    if prev[:4] != race[:4]:
        return None
    return prev


def wet_tyres_share(laps):
    """Share of laps run on intermediate/wet tyres (0.0-1.0)."""
    total = len(laps)
    if not total:
        return 0.0
    return float((~laps["Compound"].isin(COMPOUNDS)).sum()) / total


def previous_race_pace_offsets(race, data_dir="data", calendar=None,
                               calendar_path="results/race_calendar.json",
                               offsets_path="results/driver_pace_offsets.json",
                               min_clean_laps=PACE_MIN_CLEAN_LAPS):
    """Per-driver pace offsets from the most recent dry previous race.

    Walks back through the season from `race` and takes the first race
    whose wet-tyre share is at most PACE_WET_TYRE_SHARE_MAX: a wet
    previous race gives noisy pace (see the guard above), so it is
    skipped, not used. Offsets are median fuel-corrected clean lap per
    driver minus the race median, the same construction as
    race_pace_offsets, via results/driver_pace_offsets.json when it
    exists (written by the recalibration pipeline) and computed from
    the race CSV otherwise. Drivers with fewer than `min_clean_laps`
    clean laps in that race are dropped: their median is one or two
    laps and does not measure their pace.

    Returns (offsets, source_race, info). offsets is None when no
    usable previous race exists (season opener, calendar missing, or
    no dry previous race in the season); info says why. This never
    uses the race being predicted, so it is not lookahead: the
    previous race already happened before this race's qualifying.
    """
    from .data import load_laps_csv
    from .features import clean_laps

    if calendar is None:
        calendar = load_race_calendar(calendar_path)
    info = {"race": race}
    candidate = previous_race(race, calendar)
    while candidate is not None:
        path = Path(data_dir) / (race_slug(candidate) + ".csv")
        if not path.exists():
            info["reason"] = f"no laps CSV for previous race {candidate}"
            return None, None, info
        laps = load_laps_csv(path)
        if wet_tyres_share(laps) > PACE_WET_TYRE_SHARE_MAX:
            info.setdefault("skipped_wet", []).append(candidate)
            candidate = previous_race(candidate, calendar)
            continue
        clean = clean_laps(laps)
        counts = clean.groupby("Driver").size().to_dict()
        offsets = None
        offsets_from = "computed from CSV"
        p = Path(offsets_path)
        if p.exists():
            stored = json.loads(p.read_text())
            entry = stored.get("races", {}).get(candidate)
            if entry is not None:
                offsets = {d: float(v) for d, v in entry["offset_s"].items()}
                offsets_from = f"{offsets_path}"
        if offsets is None:
            offsets, _ = race_pace_offsets(laps)
        kept = {d: v for d, v in offsets.items() if counts.get(d, 0) >= min_clean_laps}
        dropped = sorted(d for d in offsets if counts.get(d, 0) < min_clean_laps)
        # Re-centre to mean zero. The offsets arrive median-referenced
        # (driver median minus the race median), but the strategy
        # baseline is a mean-referenced regression fit and qualifying
        # offsets are mean-zero by construction, so a median-referenced
        # set shifts every predicted total by its mean times the lap
        # count (2024 Dutch pace has mean -0.174 s, about -9 s over a
        # race). Re-centring changes no gaps between drivers, only the
        # reference point, so it pairs with the baseline.
        mean_kept = float(np.mean(list(kept.values()))) if kept else 0.0
        kept = {d: round(v - mean_kept, 3) for d, v in kept.items()}
        info.update({
            "source_race": candidate,
            "offsets_from": offsets_from,
            "n_drivers": len(kept),
            "dropped_few_clean_laps": dropped,
            "recentred_mean_s": round(mean_kept, 3),
        })
        return kept, candidate, info
    info["reason"] = "no previous race in this season (season opener or not in calendar)"
    return None, None, info


def blend_pace_offsets(quali_offsets, race_offsets):
    """Blend qualifying pace with previous-race pace, 50/50 where both exist.

    A driver with only one source keeps that source's offset; a driver
    with neither is absent (callers default to 0.0). Qualifying is
    dropped entirely when its spread exceeds QUALI_SPREAD_GUARD_S: a
    spread that wide means the best-of-Q1/Q2/Q3 laps mix wet and dry
    sessions and do not measure pace (2023 Dutch: 12.85 s). Returns
    (offsets, quali_used, note): quali_used is False when qualifying
    was dropped by the guard or was not supplied.
    """
    quali = dict(quali_offsets or {})
    race = dict(race_offsets or {})
    quali_used = bool(quali)
    if quali:
        vals = list(quali.values())
        if max(vals) - min(vals) > QUALI_SPREAD_GUARD_S:
            quali = {}
            quali_used = False
    out = {}
    for driver in sorted(set(quali) | set(race)):
        if driver in quali and driver in race:
            out[driver] = round(
                BLEND_QUALI_WEIGHT * quali[driver]
                + (1 - BLEND_QUALI_WEIGHT) * race[driver], 3)
        elif driver in quali:
            out[driver] = round(quali[driver], 3)
        else:
            out[driver] = round(race[driver], 3)
    # Re-centre to mean zero, as in previous_race_pace_offsets: the
    # blend of a mean-zero qualifying set and a re-centred race set is
    # already mean-zero when both sources cover the same drivers, but
    # a driver missing from one source shifts the mean, so centre it.
    if out:
        mean_out = float(np.mean(list(out.values())))
        out = {d: round(v - mean_out, 3) for d, v in out.items()}
    if not quali_used and quali_offsets:
        note = "qualifying dropped: spread over 3.0 s (wet/mixed quali)"
    elif not quali_offsets:
        note = "no qualifying: race pace only"
    elif not race_offsets:
        note = "no previous-race pace: qualifying only"
    else:
        note = "50% qualifying + 50% previous-race pace"
    return out, quali_used, note


def load_qualifying_cache(path="results/qualifying.json"):
    """Cached tif1 qualifying data: {race: {best_quali_s, offset_s, ...}}."""
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def fetch_qualifying(year, event):
    """Best qualifying time and grid position per driver, via tif1.

    Qualifying happens before the race, so using the race's own
    qualifying is not lookahead. Returns (best_quali_s, grid).
    Grid positions come from the race session's results: the qualifying
    session's GridPosition column is empty in tif1. Raises on
    network/tif1 failure; callers fall back to the cache or to
    previous-race pace.
    """
    import tif1

    session = tif1.get_session(year, event, "Q")
    session.load()
    res = session.results
    best = {}
    for _, row in res.iterrows():
        times = [row[c] for c in ("Q1", "Q2", "Q3") if pd.notna(row[c])]
        if times:
            best[row["Abbreviation"]] = min(t.total_seconds() for t in times)
    grid = {}
    try:
        race = tif1.get_session(year, event, "R")
        race.load()
        for _, row in race.results.iterrows():
            if pd.notna(row["GridPosition"]):
                grid[row["Abbreviation"]] = int(row["GridPosition"])
    except Exception:  # noqa: BLE001 - grid is display-only; quali times are the payload
        pass
    return best, grid


def fetch_classification(year, event):
    """Official finishing order and status per driver, via tif1."""
    import tif1

    session = tif1.get_session(year, event, "R")
    session.load()
    out = []
    for _, row in session.results.iterrows():
        out.append({
            "driver": row["Abbreviation"],
            "position": int(row["Position"]) if pd.notna(row["Position"]) else None,
            "status": str(row["Status"]),
            "grid": int(row["GridPosition"]) if pd.notna(row["GridPosition"]) else None,
        })
    return sorted(out, key=lambda c: (c["position"] is None, c["position"]))


# ---------------------------------------------------------------------------
# Stints, strategies, simulation
# ---------------------------------------------------------------------------

@dataclass
class StintPlan:
    compound: str
    start_lap: int  # first lap on this compound (the pit lap: fresh tyres + pit loss)
    end_lap: int    # last lap on this compound (inclusive)

    @property
    def length(self):
        return self.end_lap - self.start_lap + 1


@dataclass
class Strategy:
    """A pit plan: stints in order. The first stint starts on lap 1.

    Convention: a pit lap is the first lap on the new compound, and the
    whole measured pit loss is charged on that lap. The lap before it
    (the in-lap) is a normal lap on the old tyre. The total race time is
    identical to charging the loss on the in-lap instead; this choice
    only fixes which lap carries the loss, and it makes the per-lap
    decision data well-defined: on a pit lap, staying out means one more
    lap on the old tyre, pitting means a fresh tyre plus the pit loss.
    When comparing against actual pit laps, note the actual data marks
    the IN-lap (PitInTime): an actual stop on lap 20 is a predicted pit
    lap of 21 under this convention. ``actual_pit_lap_to_predicted`` (in
    the backtest) converts, so the comparison is like-for-like.
    """

    stints: list

    @property
    def pit_laps(self):
        return [s.start_lap for s in self.stints[1:]]

    @property
    def compounds(self):
        return [s.compound for s in self.stints]

    @property
    def n_stops(self):
        return len(self.stints) - 1

    @property
    def is_rule_legal(self):
        return len(set(self.compounds)) >= 2

    def describe(self):
        parts = [f"{s.compound} laps {s.start_lap}-{s.end_lap}" for s in self.stints]
        return " -> ".join(parts)


def strategy_from_stops(start_compound, stops, total_laps):
    """Build a Strategy from (pit_lap, compound) pairs, pit lap = first
    lap on the new compound."""
    stints = []
    start = 1
    compound = start_compound
    for pit_lap, next_compound in stops:
        stints.append(StintPlan(compound, start, pit_lap - 1))
        compound, start = next_compound, pit_lap
    stints.append(StintPlan(compound, start, total_laps))
    return Strategy(stints)


@dataclass
class LapSim:
    lap: int
    compound: str
    tyre_age: int
    corrected_s: float
    raw_s: float
    is_pit_lap: bool
    pit_loss_s: float


@dataclass
class LapDecision:
    """Per-lap decision data, so a replay mode can read it directly.

    stay_out_s: predicted raw lap time next lap if the driver stays out
        (old tyre, one lap older).
    pit_to_s: predicted raw lap time next lap if pitting to each
        compound (fresh tyre, age 1, plus the full pit loss).
    net_gain_s: stay_out_s - best pit option. Positive means pitting
        next lap is faster on that lap alone; it is almost always
        negative, because one lap of fresh-tyre gain cannot cover ~25 s
        of pit loss. The decision that matters is the crossover.
    crossover_lap: first lap of this stint where pitting beats staying
        out until the end of the stint (or the race, for the last
        stint), i.e. the cumulative fresh-tyre gain over the remaining
        laps of the stint first exceeds the pit loss. None if staying
        out wins to the end of the stint.
    crossover_gain_s: the net gain of pitting at the crossover lap.
    """

    lap: int
    compound: str
    tyre_age: int
    stay_out_s: float
    pit_to_s: dict
    best_pit_compound: str
    best_pit_s: float
    net_gain_s: float
    crossover_lap: int | None
    crossover_gain_s: float | None


@dataclass
class SimulationResult:
    driver: str
    strategy: Strategy
    total_time_s: float
    laps: list
    decisions: list
    driver_offset_s: float


def _stint_corrected_sum(params, compound, length, driver_offset_s, start_lap=1):
    """Sum of fuel-corrected lap times for a stint (analytic).

    Ages run 1..length, so sum(ages) = length*(length+1)/2. A wet
    compound uses the measured wet pace penalty for that compound
    instead of a fitted compound offset (see
    RaceConditions.wet_delta_for), and the wear slope measured from
    wet laps when one was measured (see RaceConditions.wet_wear_slope_s),
    not the dry slope: wet tyres do not wear like dry ones. When no wet
    wear slope was measured the dry slope is used and the conditions
    say so. NOTE: the lap-by-lap simulator prices wet laps through
    RaceParams.corrected_lap_time, which still uses the dry slope for
    wet compounds; the analytic totals used to rank strategies use the
    wet slope, so the two can differ by the slope gap over a wet stint.
    A dry stint that runs past the rain start splits: dry laps before
    the rain use the dry offset, laps at or after the rain start use
    the measured slicks-in-the-rain penalty. The rain-aware search
    never builds a dry stint past the rain start, so the split is a
    safety net for the plain dry search under rain conditions.
    """
    cond = params.conditions
    if compound in WET_COMPOUNDS:
        if cond is None or cond.wet_delta_s is None:
            raise ValueError(
                f"no wet pace for {compound}: set conditions with a "
                "measured wet delta first"
            )
        pace = params.baseline_corrected_s + cond.wet_delta_for(compound) + driver_offset_s
        slope = (
            cond.wet_wear_slope_s
            if cond.wet_wear_slope_s is not None
            else params.wear_slope_used
        )
        return length * pace + slope * length * (length + 1) / 2
    if cond is not None and cond.rain_start_lap is not None:
        end_lap = start_lap + length - 1
        if start_lap < cond.rain_start_lap <= end_lap:
            dry_len = cond.rain_start_lap - start_lap
            wet_len = length - dry_len
            dry_pace = params.baseline_corrected_s + params.compound_offset_s[compound] + driver_offset_s
            dry = dry_len * dry_pace + params.wear_slope_used * dry_len * (dry_len + 1) / 2
            slicks_pace = params.baseline_corrected_s + cond.slicks_penalty_s + driver_offset_s
            age_sum = (length * (length + 1) - dry_len * (dry_len + 1)) / 2
            slicks = wet_len * slicks_pace + params.wear_slope_used * age_sum
            return dry + slicks
    pace = params.baseline_corrected_s + params.compound_offset_s[compound] + driver_offset_s
    return length * pace + params.wear_slope_used * length * (length + 1) / 2


def strategy_total_time_corrected(params, strategy, driver_offset_s, lap1_loss_s=0.0):
    """Total fuel-corrected time + pit losses for a strategy (analytic).

    The fuel-inversion term summed over a whole race is a constant
    independent of strategy, so corrected totals rank strategies
    exactly like raw totals. Pit losses are charged per stop at the
    loss for that stop's lap (safety-car pit loss under a safety car,
    green otherwise). Laps run under a safety car or VSC add the
    safety-car pace delta; it is the same for every strategy, so it
    never changes which strategy wins. The lap-1 start loss is the
    same for every strategy of a driver, so it never changes which
    strategy wins either; it is included so totals compare against
    actual race times and across drivers.
    """
    total = sum(
        _stint_corrected_sum(params, s.compound, s.length, driver_offset_s, s.start_lap)
        for s in strategy.stints
    )
    total += sum(params.pit_loss_at(s.start_lap) for s in strategy.stints[1:])
    total += lap1_loss_s
    if params.conditions is not None:
        n_sc_laps = sum(
            1 for lap in range(1, params.total_laps + 1)
            if params.conditions.is_sc_lap(lap)
        )
        total += params.conditions.sc_pace_delta_s * n_sc_laps
    return total


def _lap_rows(params, strategy, driver_offset_s=0.0, lap1_loss_s=0.0):
    """Per-lap times for one driver on one strategy, no traffic.

    One source of truth for clean lap times: simulate() and the
    traffic model (simulate_race, traffic_cost_against_field) both use
    these rows. raw_s is the raw lap time including the pit loss on a
    pit lap, the lap-1 start loss on lap 1, and the safety-car pace
    delta on safety-car laps. Returns (rows, total_s): the total is
    the sum of the unrounded lap times, so it matches the analytic
    total; the rows carry the rounded values for display.
    """
    if params.pit_loss_s is None:
        raise ValueError(f"pit loss not set for {params.race}; measure it first")
    if params.total_laps <= 0:
        raise ValueError(f"total laps not set for {params.race}")
    rows = []
    total = 0.0
    for stint in strategy.stints:
        for lap in range(stint.start_lap, stint.end_lap + 1):
            age = lap - stint.start_lap + 1
            corrected = params.corrected_lap_time(stint.compound, age, driver_offset_s)
            raw = params.raw_lap_time(stint.compound, age, lap, driver_offset_s)
            raw += params.sc_pace_delta_at(lap)
            if lap == 1:
                raw += lap1_loss_s
            is_pit = lap == stint.start_lap and stint is not strategy.stints[0]
            loss = params.pit_loss_at(lap) if is_pit else 0.0
            raw_with_loss = raw + loss
            total += raw_with_loss
            rows.append(LapSim(lap, stint.compound, age, round(corrected, 3),
                               round(raw_with_loss, 3), is_pit, round(loss, 2)))
    return rows, total


def simulate(params, driver, strategy, driver_offset_s=0.0, lap1_loss_s=0.0):
    """Lap-by-lap simulation of one driver on one strategy.

    Returns a SimulationResult with per-lap times and, for every lap,
    the stay-out vs pit-to-each-compound decision data plus the stint's
    crossover lap. Total time is raw (fuel inversion applied per lap).
    Lap 1 carries the start loss (lap1_loss_s, 0 by default); traffic
    is not modelled here, it needs the other drivers, so it lives in
    simulate_race instead.
    """
    laps, total = _lap_rows(params, strategy, driver_offset_s, lap1_loss_s)
    decisions = []
    for stint in strategy.stints:
        # Crossover for this stint: horizon is the stint's planned end.
        horizon_end = stint.end_lap
        crossover_lap, crossover_gain = _crossover_for_stint(
            params, stint, horizon_end, driver_offset_s
        )
        for lap in range(stint.start_lap, stint.end_lap + 1):
            # Decision data for the NEXT lap, from the state at this lap.
            # The last lap has no next lap, so it gets no decision row.
            if lap >= params.total_laps:
                continue
            row = laps[lap - 1]
            age = row.tyre_age
            next_age = age + 1
            stay_out = params.raw_lap_time(stint.compound, next_age, lap + 1, driver_offset_s)
            stay_out += params.sc_pace_delta_at(lap + 1)
            # Pit options: the dry compounds, plus the wet compound
            # when the next lap is wet (a rain switch, not a dry stop).
            pit_compounds = list(COMPOUNDS)
            if (params.conditions is not None
                    and params.conditions.is_wet_lap(lap + 1)
                    and params.conditions.wet_compound not in pit_compounds):
                pit_compounds.append(params.conditions.wet_compound)
            pit_to = {
                c: round(
                    params.raw_lap_time(c, 1, lap + 1, driver_offset_s)
                    + params.sc_pace_delta_at(lap + 1)
                    + params.pit_loss_at(lap + 1), 3
                )
                for c in pit_compounds
            }
            best_c = min(pit_to, key=pit_to.get)
            decisions.append(LapDecision(
                lap=lap,
                compound=stint.compound,
                tyre_age=age,
                stay_out_s=round(stay_out, 3),
                pit_to_s=pit_to,
                best_pit_compound=best_c,
                best_pit_s=pit_to[best_c],
                net_gain_s=round(stay_out - pit_to[best_c], 3),
                crossover_lap=crossover_lap,
                crossover_gain_s=(round(crossover_gain, 2) if crossover_gain is not None else None),
            ))
    return SimulationResult(driver, strategy, round(total, 2), laps, decisions, driver_offset_s)


def pit_gain(params, stint, pit_lap, fresh_compound, horizon_end, driver_offset_s):
    """Net gain of pitting at pit_lap to fresh_compound, over laps pit_lap..horizon_end.

    Gain = (time on the ageing tyre over those laps) - (time on the fresh
    tyre over those laps) - pit loss. Positive means pitting wins over
    that horizon. Fuel cancels: it is the same laps either way, so
    corrected times are used. This is the arithmetic the crossover uses
    and the one the skeleton (replay) mode reports, so a reader can
    check it: gross fresh-tyre gain = net gain + pit loss.
    """
    old_sum = 0.0
    fresh_sum = 0.0
    for lap in range(pit_lap, horizon_end + 1):
        old_age = lap - stint.start_lap + 1
        fresh_age = lap - pit_lap + 1
        old_sum += params.corrected_lap_time(stint.compound, old_age, driver_offset_s, lap)
        fresh_sum += params.corrected_lap_time(fresh_compound, fresh_age, driver_offset_s, lap)
    return old_sum - fresh_sum - params.pit_loss_at(pit_lap)


def best_pit_gain(params, stint, pit_lap, horizon_end, driver_offset_s):
    """Best (compound, net gain) of pitting at pit_lap, over laps pit_lap..horizon_end."""
    best = None
    for fresh in COMPOUNDS:
        gain = pit_gain(params, stint, pit_lap, fresh, horizon_end, driver_offset_s)
        if best is None or gain > best[1]:
            best = (fresh, gain)
    return best


def _crossover_for_stint(params, stint, horizon_end, driver_offset_s):
    """First lap in this stint where pitting beats staying out to the horizon.

    For a candidate pit lap p (first lap on fresh tyres), the gain is the
    corrected time saved over laps p..horizon_end by running fresh tyres
    instead of the ageing ones, minus the pit loss. Fuel cancels: it is
    the same laps either way. Returns (pit lap, gain) or (None, None).
    The best fresh compound is tried for each candidate lap.
    """
    for pit_lap in range(stint.start_lap + 1, horizon_end + 1):
        best_compound, best_gain = best_pit_gain(
            params, stint, pit_lap, horizon_end, driver_offset_s)
        if best_gain is not None and best_gain > 0:
            return pit_lap, best_gain
    return None, None


# ---------------------------------------------------------------------------
# Track position: lap-1 start loss, traffic, undercut, running order
# ---------------------------------------------------------------------------

def lap1_loss_s(grid_position):
    """Lap-1 start loss in seconds for a grid slot.

    Measured from the race CSVs: lap-1 fuel-corrected time minus the
    driver's median corrected clean lap, by grid position, over the
    four races with a cached grid (2023/2024/2025 Monza, 2023
    Singapore; 76 driver-races). The linear fit is loss = 2.65 +
    0.40 * grid (R2 0.68, residual std 1.6 s): pole loses about 3.1 s,
    P10 about 6.7 s, P20 about 10.7 s. The level agrees with the
    per-race medians across all 61 dry races (median of medians 7.6 s),
    but 13 races have a lap-1 incident or safety car with a median
    loss over 15 s, up to 37 s: the model does not capture those, it
    prices a clean start only. No grid (a driver missing from the
    qualifying cache) gets the mean-grid loss, 6.9 s.
    """
    if grid_position is None:
        return LAP1_LOSS_NO_GRID_S
    return round(LAP1_LOSS_INTERCEPT_S + LAP1_LOSS_PER_GRID_S * grid_position, 2)


def _traffic_cost_for_lap(gap_s, my_clean_s, ahead_clean_s, laps_behind_including_this):
    """Traffic cost for one lap spent behind the car ahead.

    Measured: laps run within 1.0 s of a car ahead that is slower than
    the follower's median pace run a median +0.51 s/lap against the
    follower's own median clean lap, while clean-air laps run -0.12
    s/lap (61 dry races, 8,532 following laps, 25,001 clean-air
    laps), so the excess is about 0.6 s/lap and the model charges
    0.5 s/lap, the median following delta itself. The cost applies
    only when the car ahead is slower than me this lap: when the car
    ahead is faster I am not held up, I fall back. No cost on lap 1
    (the start loss covers it), on safety-car laps (no overtaking
    under the safety car), or on a lap where I pit or the car ahead
    pits. Pass rule (estimate, not measured): after
    TRAFFIC_PASS_LAPS laps behind the same car, when I am at least
    TRAFFIC_PASS_PACE_GAP_S faster per lap, the cost is waived and the
    gap closes at the pace advantage, so the pass happens instead of
    the follower being stuck forever behind a car 0.1 s/lap slower.
    """
    if gap_s is None or not 0.0 < gap_s <= TRAFFIC_GAP_S:
        return 0.0
    if ahead_clean_s <= my_clean_s:
        return 0.0
    if (laps_behind_including_this >= TRAFFIC_PASS_LAPS
            and ahead_clean_s - my_clean_s >= TRAFFIC_PASS_PACE_GAP_S):
        return 0.0
    return TRAFFIC_COST_S_PER_LAP


@dataclass
class RaceSimLap:
    lap: int
    raw_s: float  # lap time including traffic cost, pit loss, lap-1 loss
    traffic_cost_s: float
    gap_to_ahead_s: float | None  # gap to the car ahead at lap start
    position: int  # position at lap start


@dataclass
class UndercutEvent:
    """What one pit did to a driver's track position, from the joint sim.

    position_before is the position at the start of the pit lap,
    position_after 10 laps later. cars_undercut are the cars that were
    ahead at the pit lap and are behind 10 laps later: the undercut,
    whether the driver passed them on track on fresh tyres or they
    pitted a few laps later and rejoined behind. A rival pitting after
    you is the undercut working, not a reason to exclude them.
    gap_to_ahead_after_s is the gap to the car that was immediately
    ahead at the pit lap, 10 laps later (negative means the driver is
    now ahead of that car). A pit that loses positions has an empty
    cars_undercut and a worse position_after.
    """

    driver: str
    pit_lap: int
    pit_compound: str
    position_before: int
    position_after: int
    cars_undercut: list
    ahead_driver: str | None
    ahead_compound: str | None
    ahead_tyre_age: int | None
    gap_to_ahead_at_pit_s: float | None
    gap_to_ahead_after_s: float | None


@dataclass
class RaceSimulation:
    """Joint race simulation: every driver, one running order.

    totals_s includes lap-1 loss, pit losses, and traffic cost, so it
    is the total the finishing order is ranked by. laps are per driver
    per lap with the traffic cost and the gap to the car ahead.
    field_cum_s maps lap -> {driver: cumulative time at that lap's
    start} and field_clean_s maps driver -> [clean lap per lap]; they
    are the fixed field a single driver is re-priced against in
    traffic_cost_against_field.
    """

    drivers: list
    totals_s: dict
    traffic_cost_s: dict
    lap1_loss_s: dict
    positions: dict
    laps: dict
    undercuts: dict
    field_cum_s: dict
    field_clean_s: dict
    field_pit_laps: dict


def _undercut_events(strategy_of, pos_at_start, final_positions,
                     cum_at_start, final_cum):
    """Undercut events for every pit in the joint sim (see UndercutEvent)."""
    total_laps = max(cum_at_start) if cum_at_start else 0
    out = {}
    for driver, strategy in strategy_of.items():
        events = []
        for pit_lap in strategy.pit_laps:
            after_lap = min(pit_lap + UNDERCUT_WINDOW_LAPS, total_laps)
            pos_before = pos_at_start[pit_lap][driver]
            if after_lap < total_laps:
                pos_after_map = pos_at_start[after_lap + 1]
                cum_after = cum_at_start[after_lap + 1]
            else:
                pos_after_map = final_positions
                cum_after = final_cum
            pos_after = pos_after_map[driver]
            ahead_at_pit = [d for d, p in pos_at_start[pit_lap].items()
                            if p < pos_before]
            undercut = [d for d in ahead_at_pit
                        if pos_after_map[d] > pos_after]
            ahead_driver = None
            ahead_compound = None
            ahead_age = None
            gap_pit = None
            gap_after = None
            if pos_before > 1:
                ahead_driver = next(
                    d for d, p in pos_at_start[pit_lap].items()
                    if p == pos_before - 1)
                gap_pit = (cum_at_start[pit_lap][driver]
                           - cum_at_start[pit_lap][ahead_driver])
                ahead_stint = next(
                    s for s in strategy_of[ahead_driver].stints
                    if s.start_lap <= pit_lap <= s.end_lap)
                ahead_compound = ahead_stint.compound
                ahead_age = pit_lap - ahead_stint.start_lap + 1
                gap_after = cum_after[driver] - cum_after[ahead_driver]
            pit_compound = next(
                s.compound for s in strategy.stints if s.start_lap == pit_lap)
            events.append(UndercutEvent(
                driver=driver,
                pit_lap=pit_lap,
                pit_compound=pit_compound,
                position_before=pos_before,
                position_after=pos_after,
                cars_undercut=sorted(undercut),
                ahead_driver=ahead_driver,
                ahead_compound=ahead_compound,
                ahead_tyre_age=ahead_age,
                gap_to_ahead_at_pit_s=round(gap_pit, 2) if gap_pit is not None else None,
                gap_to_ahead_after_s=round(gap_after, 2) if gap_after is not None else None,
            ))
        out[driver] = events
    return out


def simulate_race(params, plans):
    """Joint lap-by-lap simulation of all drivers with a running order.

    plans is [(driver, strategy, driver_offset_s, grid_position,
    lap1_loss_s)]. Each driver's clean laps come from _lap_rows (the
    same rows simulate() uses), then the race is run lap by lap in
    running order: the order at each lap start is by cumulative time
    (lap 1 by grid), and a driver within 1.0 s of a slower car ahead
    pays the traffic cost for that lap (see _traffic_cost_for_lap).
    Positions come from cumulative time including traffic, so a driver
    who pits early on fresh tyres closes on the cars ahead on old
    tyres and passes them: that is the undercut, priced in the totals
    and recorded per pit in undercuts.

    Limits, stated plainly: the running order is by cumulative time,
    not by on-track position with blue flags or lapped traffic; a
    driver who is passed loses no time for it, only the follower pays
    while behind; the pass rule (3 laps, 0.2 s/lap) is an estimate,
    not measured; safety-car laps charge no traffic (the field is
    bunched, no overtaking). The strategies simulated here are the
    ones predict_race passes in: the joint sim prices track position,
    it does not choose strategies, except through the re-rank in
    predict_race.
    """
    sims = {}
    for driver, strategy, offset, _, loss in plans:
        sims[driver] = simulate(params, driver, strategy, offset, lap1_loss_s=loss)
    drivers = [p[0] for p in plans]
    grid_of = {p[0]: (p[3] if p[3] is not None else 99) for p in plans}
    strategy_of = {p[0]: p[1] for p in plans}
    total_laps = params.total_laps
    clean_of = {d: [r.raw_s - r.pit_loss_s for r in sims[d].laps] for d in drivers}
    pit_laps_of = {d: set(sims[d].strategy.pit_laps) for d in drivers}
    cum = {d: 0.0 for d in drivers}
    traffic = {d: 0.0 for d in drivers}
    behind = {d: (None, 0) for d in drivers}  # (car ahead, consecutive laps)
    laps_out = {d: [] for d in drivers}
    cum_at_start = {}
    order = sorted(drivers, key=lambda d: grid_of[d])
    for lap in range(1, total_laps + 1):
        if lap > 1:
            order = sorted(drivers, key=lambda d: (cum[d], grid_of[d]))
        cum_at_start[lap] = dict(cum)
        is_sc = params.conditions is not None and params.conditions.is_sc_lap(lap)
        for i, d in enumerate(order):
            row = sims[d].laps[lap - 1]
            my_clean = clean_of[d][lap - 1]
            cost = 0.0
            gap = None
            if lap > 1 and not is_sc and i > 0 and lap not in pit_laps_of[d]:
                ahead = order[i - 1]
                gap = cum_at_start[lap][d] - cum_at_start[lap][ahead]
                if lap not in pit_laps_of[ahead]:
                    ahead_clean = clean_of[ahead][lap - 1]
                    prev_ahead, prev_n = behind[d]
                    n = prev_n + 1 if prev_ahead == ahead else 1
                    behind[d] = (ahead, n)
                    cost = _traffic_cost_for_lap(gap, my_clean, ahead_clean, n)
                else:
                    behind[d] = (None, 0)
            else:
                behind[d] = (None, 0)
            traffic[d] += cost
            cum[d] += row.raw_s + cost
            laps_out[d].append(RaceSimLap(
                lap=lap,
                raw_s=round(row.raw_s + cost, 3),
                traffic_cost_s=round(cost, 2),
                gap_to_ahead_s=round(gap, 2) if gap is not None else None,
                position=i + 1,
            ))
    final_order = sorted(drivers, key=lambda d: (cum[d], grid_of[d]))
    positions = {d: i + 1 for i, d in enumerate(final_order)}
    pos_at_start = {}
    for lap in range(1, total_laps + 1):
        if lap == 1:
            lap_order = sorted(drivers, key=lambda d: grid_of[d])
        else:
            lap_order = sorted(drivers, key=lambda d: (cum_at_start[lap][d], grid_of[d]))
        pos_at_start[lap] = {d: i + 1 for i, d in enumerate(lap_order)}
    undercuts = _undercut_events(
        strategy_of, pos_at_start, positions, cum_at_start, dict(cum))
    return RaceSimulation(
        drivers=drivers,
        totals_s={d: round(cum[d], 2) for d in drivers},
        traffic_cost_s={d: round(traffic[d], 2) for d in drivers},
        lap1_loss_s={p[0]: p[4] for p in plans},
        positions=positions,
        laps=laps_out,
        undercuts=undercuts,
        field_cum_s=cum_at_start,
        field_clean_s=clean_of,
        field_pit_laps=pit_laps_of,
    )


def traffic_cost_against_field(params, strategy, driver_offset_s, lap1_loss_s,
                               field, driver):
    """Traffic cost of one driver on one strategy against fixed field trajectories.

    `field` is a RaceSimulation from an earlier joint sim; every other
    driver's lap times are fixed at their pass-1 values, so this is a
    one-step best response, not an equilibrium: it prices the traffic
    a strategy would meet, it does not re-solve the whole race. The
    driver being priced is excluded from the field. The same traffic
    rule as simulate_race applies (gap, slower car ahead, pass waiver,
    no cost on lap 1, safety-car laps, or pit laps).
    """
    rows, _ = _lap_rows(params, strategy, driver_offset_s, lap1_loss_s)
    clean = [r.raw_s - r.pit_loss_s for r in rows]
    pit_laps = set(strategy.pit_laps)
    total_laps = params.total_laps
    others = [d for d in field.drivers if d != driver]
    cum = 0.0
    cost_total = 0.0
    behind = (None, 0)
    for lap in range(1, total_laps + 1):
        start = field.field_cum_s[lap]
        ahead = None
        gap = None
        for d in others:
            g = cum - start[d]
            if g > 0 and (gap is None or g < gap):
                gap = g
                ahead = d
        cost = 0.0
        is_sc = params.conditions is not None and params.conditions.is_sc_lap(lap)
        if (lap > 1 and not is_sc and ahead is not None
                and lap not in pit_laps
                and lap not in field.field_pit_laps[ahead]):
            ahead_clean = field.field_clean_s[ahead][lap - 1]
            prev_ahead, prev_n = behind
            n = prev_n + 1 if prev_ahead == ahead else 1
            behind = (ahead, n)
            cost = _traffic_cost_for_lap(gap, clean[lap - 1], ahead_clean, n)
        else:
            behind = (None, 0)
        cost_total += cost
        cum += rows[lap - 1].raw_s + cost
    return round(cost_total, 2)


def _rerank_against_field(params, preds, field):
    """Re-price each driver's top analytic candidates against the fixed field.

    For each driver, the top TRAFFIC_RERANK_TOP_N candidates by analytic
    total are re-scored as analytic total + traffic cost against the
    field from the first joint sim, and the best of those replaces the
    search best when it wins. A traffic cost that is the same for every
    candidate cannot change a choice, so only candidates whose traffic
    differs can move the call: typically a pit lap that rejoins the
    driver into a train versus one that rejoins them into clean air.
    The search best's analytic total (best_total_time_s) is kept as
    the analytic number; the joint total is what ranks drivers.
    """
    fuel_const = FUEL_SECONDS_PER_LAP * sum(
        params.total_laps - lap for lap in range(1, params.total_laps + 1))
    for p in preds:
        best_traffic_total = None
        best_choice = None
        for strat, raw_total in p.search.alternatives[:TRAFFIC_RERANK_TOP_N]:
            analytic = raw_total - fuel_const
            cost = traffic_cost_against_field(
                params, strat, p.offset_s, p.lap1_loss_s, field, p.driver)
            total = analytic + cost
            if best_traffic_total is None or total < best_traffic_total:
                best_traffic_total = total
                best_choice = (strat, analytic)
        if best_choice is None:
            continue
        strat, analytic = best_choice
        if strat is p.search.best:
            continue
        p.search.best = strat
        p.search.n_stops = strat.n_stops
        p.search.best_total_time_s = round(analytic + fuel_const, 2)
        p.search.best_simulation = simulate(
            params, p.driver, strat, p.offset_s, lap1_loss_s=p.lap1_loss_s)


# ---------------------------------------------------------------------------
# Strategy search
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    driver: str
    start_compound: str
    best: Strategy
    best_total_time_s: float
    best_simulation: SimulationResult
    alternatives: list  # [(strategy, total_time_s)] sorted fastest first
    n_evaluated: int
    n_stops: int


def search_strategy_with_rain(params, driver, start_compound, driver_offset_s=0.0,
                              min_stint=MIN_STINT_LAPS):
    """Search strategies for a race where rain starts at a known lap.

    The wet switch is a pit at the rain lap (first lap on the wet
    compound); a pre-emptive stop before the rain is not modelled.
    The dry part before the rain is searched over 0 or 1 dry stops.
    The wet part is searched over three shapes, not just one wet stint
    to the end: a single wet stint; a second wet stop (fresh wet tyres,
    same compound or the other wet compound, e.g. intermediates then
    wets); and, when the track dries, a switch back to slicks at or
    after the drying lap. The two-compound rule is satisfied by the
    wet tyre: in the real rules, using a wet tyre meets the compound
    requirement. A dry stint that runs past the rain lap is never
    considered: staying out on slicks in the rain costs the measured
    slicks penalty per lap, so it always loses. At most one stop is
    allowed after the rain switch (the switch plus one more); a
    second wet stop followed by a switch back to slicks is not
    searched. Wet stints use a shorter minimum (WET_MIN_STINT_LAPS):
    wet stops are often reactive, and at 2023 Dutch the second wet
    stops followed a 3-lap wet stint. A race whose rain starts on lap
    1 starts on the wet compound (no dry part); a forced opening
    stint shorter than the minimum is allowed when the rain starts
    before the minimum stint length.
    """
    cond = params.conditions
    rain_lap = cond.rain_start_lap
    wet = cond.wet_compound
    dry_lap = cond.dry_lap
    total_laps = params.total_laps
    candidates = []

    def consider(stints):
        for i, s in enumerate(stints):
            if s.length <= 0:
                return
            minimum = WET_MIN_STINT_LAPS if s.compound in WET_COMPOUNDS else min_stint
            if i == 0 and rain_lap <= min_stint:
                # Forced short opening stint: the rain starts before a
                # full stint is possible.
                minimum = 1
            if (s.compound in WET_COMPOUNDS
                    and total_laps - wet_start + 1 < WET_MIN_STINT_LAPS):
                # Forced short wet phase: the rain starts too late for
                # a full wet stint.
                minimum = 1
            if s.length < minimum:
                return
        strategy = Strategy(stints)
        candidates.append((strategy_total_time_corrected(params, strategy, driver_offset_s), strategy))

    # Dry part: stints covering laps 1..rain_lap-1. None when the race
    # starts wet (rain at lap 1, or the start compound is already wet).
    starts_wet = rain_lap <= 1 or start_compound in WET_COMPOUNDS
    if starts_wet:
        dry_plans = [[]]
    else:
        dry_plans = [[StintPlan(start_compound, 1, rain_lap - 1)]]
        for p in range(1 + min_stint, rain_lap - min_stint + 1):
            for second in COMPOUNDS:
                if second == start_compound:
                    continue
                dry_plans.append([
                    StintPlan(start_compound, 1, p - 1),
                    StintPlan(second, p, rain_lap - 1),
                ])

    # Wet part: stints covering wet_start..total_laps. When the race
    # starts wet the wet phase starts on lap 1 on the start compound;
    # otherwise it starts at the rain lap on the wet compound.
    wet_start = 1 if starts_wet else rain_lap
    if rain_lap <= 1:
        wet_first = wet
    elif start_compound in WET_COMPOUNDS:
        wet_first = start_compound
    else:
        wet_first = wet
    wet_plans = [[StintPlan(wet_first, wet_start, total_laps)]]
    # Second wet stop: fresh wet tyres at lap q.
    for q in range(wet_start + WET_MIN_STINT_LAPS,
                   total_laps - WET_MIN_STINT_LAPS + 2):
        for wet2 in WET_COMPOUNDS:
            wet_plans.append([
                StintPlan(wet_first, wet_start, q - 1),
                StintPlan(wet2, q, total_laps),
            ])
    # Switch back to slicks once the track has dried.
    if dry_lap is not None:
        for q in range(max(dry_lap, wet_start + WET_MIN_STINT_LAPS),
                       total_laps - min_stint + 2):
            for dry in COMPOUNDS:
                wet_plans.append([
                    StintPlan(wet_first, wet_start, q - 1),
                    StintPlan(dry, q, total_laps),
                ])
    for dry_stints in dry_plans:
        for wet_stints in wet_plans:
            consider(dry_stints + wet_stints)
    if not candidates:
        raise ValueError(f"no legal rain strategy for {driver} at {params.race}")
    candidates.sort(key=lambda t: t[0])
    n_evaluated = len(candidates)
    best_total, best = candidates[0]
    fuel_const = FUEL_SECONDS_PER_LAP * sum(total_laps - lap for lap in range(1, total_laps + 1))
    best_sim = simulate(params, driver, best, driver_offset_s)
    alternatives = [(s, round(t + fuel_const, 2)) for t, s in candidates]
    return SearchResult(
        driver=driver,
        start_compound=start_compound,
        best=best,
        best_total_time_s=round(best_total + fuel_const, 2),
        best_simulation=best_sim,
        alternatives=alternatives,
        n_evaluated=n_evaluated,
        n_stops=best.n_stops,
    )


def search_strategy(params, driver, start_compound, driver_offset_s=0.0,
                    max_stops=2, min_stint=MIN_STINT_LAPS, lap1_loss_s=0.0):
    """Grid search over 1-stop and 2-stop strategies, lowest total wins.

    The grid is every legal pit lap (step 1) and every compound choice,
    subject to the two-compound rule and a minimum stint length. Totals
    use the analytic corrected-time formula, which ranks strategies
    exactly like the lap-by-lap simulator (checked by test). The best
    strategy is then run through the full lap-by-lap simulator so the
    returned result carries the per-lap decision data. Every alternative
    considered is returned, so the choice can be checked. The lap-1
    start loss is strategy-independent, so it never changes which
    strategy wins; it is included so the reported total compares
    against actual race times.

    When race conditions include rain, the rain-aware search is used
    instead: the wet switch at the rain lap is mandatory and the dry
    part before it is searched over 0 or 1 stops.
    """
    if params.conditions is not None and params.conditions.rain_start_lap is not None:
        result = search_strategy_with_rain(params, driver, start_compound, driver_offset_s, min_stint)
        # Lap-1 loss is strategy-independent, so it cannot change the
        # rain search's choice; it is added to the reported totals
        # only. search_strategy_with_rain itself is not changed.
        if lap1_loss_s:
            result.best_total_time_s = round(result.best_total_time_s + lap1_loss_s, 2)
            result.alternatives = [(s, round(t + lap1_loss_s, 2))
                                   for s, t in result.alternatives]
            first = result.best_simulation.laps[0]
            first.raw_s = round(first.raw_s + lap1_loss_s, 3)
            result.best_simulation.total_time_s = round(
                result.best_simulation.total_time_s + lap1_loss_s, 2)
        return result
    total_laps = params.total_laps
    if params.pit_loss_s is None:
        raise ValueError(f"pit loss not set for {params.race}")
    candidates = []

    def consider(strategy):
        if not strategy.is_rule_legal:
            return
        if any(s.length < min_stint for s in strategy.stints):
            return
        candidates.append((strategy_total_time_corrected(params, strategy, driver_offset_s, lap1_loss_s), strategy))

    # 1-stop: one pit lap, second compound different from the start.
    for pit_lap in range(1 + min_stint, total_laps - min_stint + 2):
        for second in COMPOUNDS:
            if second == start_compound:
                continue
            consider(strategy_from_stops(start_compound, [(pit_lap, second)], total_laps))
    # 2-stop: two pit laps, at least two distinct compounds overall.
    if max_stops >= 2:
        for p1 in range(1 + min_stint, total_laps - 2 * min_stint + 2):
            for p2 in range(p1 + min_stint, total_laps - min_stint + 2):
                for c1 in COMPOUNDS:
                    for c2 in COMPOUNDS:
                        if len({start_compound, c1, c2}) < 2:
                            continue
                        consider(strategy_from_stops(
                            start_compound, [(p1, c1), (p2, c2)], total_laps))
    if not candidates:
        raise ValueError(f"no legal strategy for {driver} at {params.race}")
    candidates.sort(key=lambda t: t[0])
    n_evaluated = len(candidates)
    best_total, best = candidates[0]
    # Raw total for reporting: corrected total + fuel constant + pit losses
    # are already in the corrected total; convert by adding the fuel sum.
    fuel_const = FUEL_SECONDS_PER_LAP * sum(total_laps - lap for lap in range(1, total_laps + 1))
    best_sim = simulate(params, driver, best, driver_offset_s, lap1_loss_s)
    alternatives = [(s, round(t + fuel_const, 2)) for t, s in candidates]
    return SearchResult(
        driver=driver,
        start_compound=start_compound,
        best=best,
        best_total_time_s=round(best_total + fuel_const, 2),
        best_simulation=best_sim,
        alternatives=alternatives,
        n_evaluated=n_evaluated,
        n_stops=best.n_stops,
    )


# ---------------------------------------------------------------------------
# Race prediction
# ---------------------------------------------------------------------------

@dataclass
class DriverEntry:
    driver: str
    grid_position: int | None
    start_compound: str
    offset_s: float


@dataclass
class DriverPrediction:
    driver: str
    grid_position: int | None
    start_compound: str
    offset_s: float
    search: SearchResult
    predicted_position: int | None = None
    joint_total_s: float | None = None
    traffic_cost_total_s: float = 0.0
    lap1_loss_s: float = 0.0
    undercut_events: list = field(default_factory=list)

    @property
    def predicted_total_s(self):
        # The joint race total when predict_race ran the joint sim;
        # before that, the independent search total.
        return self.joint_total_s if self.joint_total_s is not None else self.search.best_total_time_s


@dataclass
class RacePrediction:
    race: str
    params: RaceParams
    drivers: list  # DriverPrediction, in predicted finishing order
    wet_check: dict
    in_training: bool
    race_simulation: RaceSimulation | None = None


def predict_race(params, entries, wet_check=None):
    """Predict every driver's optimal strategy and rank by total time.

    Three passes. First, each driver's best strategy is searched
    independently (tyre arithmetic only). Second, the race is simulated
    jointly with a running order (simulate_race) and each driver's
    strategy is re-ranked against that fixed field: the top 30 analytic
    candidates are re-priced with the traffic they would meet, so a pit
    call can move because of track position, not just tyre arithmetic.
    Third, the race is simulated jointly again on the re-ranked
    strategies, and the finishing order comes from those joint totals,
    which include lap-1 start loss and traffic cost. The re-rank is
    one best-response step against the first pass, not an equilibrium,
    and the joint sim prices track position: it does not choose
    strategies except through the re-rank.
    """
    preds = []
    for e in entries:
        loss = lap1_loss_s(e.grid_position)
        search = search_strategy(params, e.driver, e.start_compound, e.offset_s,
                                 lap1_loss_s=loss)
        preds.append(DriverPrediction(e.driver, e.grid_position, e.start_compound,
                                      e.offset_s, search, lap1_loss_s=loss))
    plans = [(p.driver, p.search.best, p.offset_s, p.grid_position, p.lap1_loss_s)
             for p in preds]
    sim = simulate_race(params, plans)
    _rerank_against_field(params, preds, sim)
    plans = [(p.driver, p.search.best, p.offset_s, p.grid_position, p.lap1_loss_s)
             for p in preds]
    sim = simulate_race(params, plans)
    for p in preds:
        p.joint_total_s = sim.totals_s[p.driver]
        p.traffic_cost_total_s = sim.traffic_cost_s[p.driver]
        p.undercut_events = sim.undercuts.get(p.driver, [])
    preds.sort(key=lambda p: p.predicted_total_s)
    for i, p in enumerate(preds):
        p.predicted_position = i + 1
    return RacePrediction(params.race, params, preds, wet_check or {},
                          params.in_training, sim)


# ---------------------------------------------------------------------------
# Actuals and backtest
# ---------------------------------------------------------------------------

def actual_pit_lap_to_predicted(in_lap):
    """Actual data marks the in-lap; the simulator's pit lap is the first
    lap on the new compound, i.e. in-lap + 1."""
    return in_lap + 1


def actual_race_results(laps, classification=None):
    """Actual strategies and total times from a race's laps table.

    Total time is the sum of lap times and is only comparable for
    drivers who ran the full distance; lapped finishers ran fewer laps
    and DNFs fewer still, so their totals are flagged, not compared.
    Lap 1 times are missing (NaN) for some drivers in the data; a
    missing lap time makes the total a lower bound and is flagged.
    Laps over 300 s are red-flag suspensions (the clock stopped while
    the race was suspended; the 2023 Dutch GP has a 2625 s lap), not
    racing laps, so they are excluded from the total and counted
    separately: the model predicts racing time, not suspension time.
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    total_laps = int(df["LapNumber"].max())
    pos = {}
    if classification:
        for c in classification:
            pos[c["driver"]] = c
    out = {}
    for driver, g in df.groupby("Driver"):
        g = g.sort_values("LapNumber")
        stints = []
        for _, s in g.groupby("Stint"):
            stints.append({
                "compound": str(s["Compound"].iloc[0]),
                "start_lap": int(s["LapNumber"].min()),
                "end_lap": int(s["LapNumber"].max()),
            })
        in_laps = [int(x) for x in g[g["PitInTime"].notna()]["LapNumber"]]
        ran = int(g["LapNumber"].max())
        n_laps = len(g)
        missing_lt = int(g["lt"].isna().sum())
        red_flag_laps = g[g["lt"] > 300.0]
        red_flag_time = round(float(red_flag_laps["lt"].sum()), 2) if len(red_flag_laps) else 0.0
        racing = g[(g["lt"].notna()) & (g["lt"] <= 300.0)]
        total = round(float(racing["lt"].sum()), 2) if missing_lt == 0 else None
        cls = pos.get(driver, {})
        out[driver] = {
            "driver": driver,
            "stints": stints,
            "start_compound": stints[0]["compound"] if stints else None,
            "actual_pit_laps_in": in_laps,
            "actual_pit_laps_predicted_convention": [actual_pit_lap_to_predicted(x) for x in in_laps],
            "actual_compounds": [s["compound"] for s in stints],
            "n_stops": len(in_laps),
            "laps_run": ran,
            "full_distance": ran >= total_laps and n_laps >= total_laps,
            "missing_lap_times": missing_lt,
            "red_flag_laps": int(len(red_flag_laps)),
            "red_flag_time_s": red_flag_time,
            "total_time_s": total,
            "finish_position": cls.get("position"),
            "status": cls.get("status"),
        }
    return out, total_laps


def backtest(params, entries, laps, classification=None, wet_check=None):
    """Predict a race and compare against what actually happened.

    The model was trained on these races, so this is NOT a clean
    out-of-sample prediction: the baseline, wear slope and compound
    offsets were fitted on the very laps being predicted. It is a sanity
    check that the strategy layer reproduces plausible strategies, and
    the training overlap is labelled everywhere the results appear.
    """
    prediction = predict_race(params, entries, wet_check)
    actuals, _ = actual_race_results(laps, classification)
    rows = []
    for p in prediction.drivers:
        a = actuals.get(p.driver, {})
        pred_stops = p.search.best.pit_laps
        act_stops = a.get("actual_pit_laps_predicted_convention", [])
        rows.append({
            "driver": p.driver,
            "grid": p.grid_position,
            "offset_s": p.offset_s,
            "predicted_position": p.predicted_position,
            "actual_position": a.get("finish_position"),
            "predicted_total_s": p.predicted_total_s,
            "actual_total_s": a.get("total_time_s"),
            "total_time_error_s": (
                round(p.predicted_total_s - a["total_time_s"], 2)
                if a.get("total_time_s") is not None and a.get("full_distance")
                and a.get("missing_lap_times", 0) == 0 else None
            ),
            "predicted_pit_laps": pred_stops,
            "actual_pit_laps": act_stops,
            "pit_lap_errors": [pp - aa for pp, aa in zip(pred_stops, act_stops)],
            "predicted_compounds": p.search.best.compounds,
            "actual_compounds": a.get("actual_compounds"),
            "predicted_stops": p.search.best.n_stops,
            "actual_stops": a.get("n_stops"),
            "start_compound": p.start_compound,
            "full_distance": a.get("full_distance"),
            "status": a.get("status"),
        })
    pred_winner = prediction.drivers[0].driver if prediction.drivers else None
    actual_winner = None
    if classification:
        winners = [c["driver"] for c in classification if c["position"] == 1]
        actual_winner = winners[0] if winners else None
    pred_top3 = [p.driver for p in prediction.drivers[:3]]
    actual_top3 = []
    if classification:
        actual_top3 = [c["driver"] for c in sorted(
            [c for c in classification if c["position"] is not None],
            key=lambda c: c["position"])[:3]]
    conditions_check = _conditions_check(params, prediction, actuals)
    return {
        "race": params.race,
        "in_training": True,
        "training_overlap_note": (
            "IN-SAMPLE BACKTEST: the linear model was trained on this race. "
            "The baseline, wear slope and compound offsets were fitted on "
            "these laps, so this is a sanity check, not a clean prediction."
        ),
        "wet_check": wet_check or {},
        "params": {
            "baseline_corrected_s": params.baseline_corrected_s,
            "wear_slope_raw": params.wear_slope_raw,
            "wear_slope_used": params.wear_slope_used,
            "wear_clipped": params.clipped,
            "compound_offset_s": params.compound_offset_s,
            "linear_mae_s": params.linear_mae_s,
            "pit_loss_s": params.pit_loss_s,
            "total_laps": params.total_laps,
        },
        "predicted_winner": pred_winner,
        "actual_winner": actual_winner,
        "winner_correct": pred_winner == actual_winner,
        "predicted_top3": pred_top3,
        "actual_top3": actual_top3,
        "top3_correct": sum(1 for d in pred_top3 if d in actual_top3),
        "conditions_check": conditions_check,
        "rows": rows,
    }


def _conditions_check(params, prediction, actuals):
    """Did the prediction react to the race conditions?

    For each safety-car/VSC period: how many drivers did the model
    pit inside it, versus how many actually did. For rain: the
    predicted wet-switch lap per driver versus the actual first lap
    on the wet compound. Empty dict when the race had no conditions.
    A safety-car pit is counted when the predicted pit lap (first lap
    on the new compound) falls inside the period or on the lap right
    after it (a stop taken as the safety car pulls in).
    """
    cond = params.conditions
    if cond is None or (not cond.sc_periods and cond.rain_start_lap is None):
        return {}
    out = {}
    if cond.sc_periods:
        sc_checks = []
        for start, end, kind in cond.sc_periods:
            pred_pitted = []
            act_pitted = []
            for p in prediction.drivers:
                if any(start <= pit <= end + 1 for pit in p.search.best.pit_laps):
                    pred_pitted.append(p.driver)
            for driver, a in actuals.items():
                if any(start <= pit <= end + 1 for pit in a.get("actual_pit_laps_predicted_convention", [])):
                    act_pitted.append(driver)
            sc_checks.append({
                "kind": kind,
                "laps": [start, end],
                "predicted_pitted": sorted(pred_pitted),
                "actual_pitted": sorted(act_pitted),
                "predicted_n": len(pred_pitted),
                "actual_n": len(act_pitted),
            })
        out["safety_car"] = sc_checks
    if cond.rain_start_lap is not None:
        pred_switch = {}
        act_switch = {}
        for p in prediction.drivers:
            for s in p.search.best.stints:
                if s.compound == cond.wet_compound:
                    pred_switch[p.driver] = s.start_lap
                    break
        # The actual switch that matters is the one at the
        # strategy-relevant rain onset, not the first wet stint of the
        # race: a race can have an early shower and a later one (2023
        # Dutch rained on laps 2-10 and again from lap 61), and the
        # model only models the onset that runs to the end. So the
        # actual switch is the first wet stint starting at or after
        # the rain start lap.
        for driver, a in actuals.items():
            for s in a.get("stints", []):
                if s["compound"] == cond.wet_compound and s["start_lap"] >= cond.rain_start_lap:
                    act_switch[driver] = s["start_lap"]
                    break
        errs = [pred_switch[d] - act_switch[d] for d in pred_switch if d in act_switch]
        # Second wet stops: a further stop after the rain switch (fresh
        # wet tyres, or a switch back to slicks once the track dries).
        # Predicted: a stint starting after the first wet stint in the
        # predicted strategy. Actual: a second wet stint starting at or
        # after the rain start, or a dry stint starting at or after the
        # drying lap.
        pred_second = {}
        for p in prediction.drivers:
            wet_stints = [s for s in p.search.best.stints
                          if s.compound in WET_COMPOUNDS
                          and s.start_lap >= cond.rain_start_lap]
            after = [s for s in p.search.best.stints
                     if s.start_lap > (wet_stints[0].start_lap if wet_stints else -1)]
            if wet_stints and after:
                pred_second[p.driver] = after[0].start_lap
        act_second = {}
        for driver, a in actuals.items():
            wet_starts = [s["start_lap"] for s in a.get("stints", [])
                          if s["compound"] in WET_COMPOUNDS
                          and s["start_lap"] >= cond.rain_start_lap]
            dry_after = [s["start_lap"] for s in a.get("stints", [])
                         if s["compound"] not in WET_COMPOUNDS
                         and cond.dry_lap is not None
                         and s["start_lap"] >= cond.dry_lap]
            second = ([s for s in wet_starts[1:]] if len(wet_starts) > 1 else [])
            second = second + dry_after
            if second:
                act_second[driver] = min(second)
        out["rain"] = {
            "rain_start_lap": cond.rain_start_lap,
            "rain_end_lap": cond.rain_end_lap,
            "dry_lap": cond.dry_lap,
            "rain_level": cond.rain_level,
            "wet_compound": cond.wet_compound,
            "predicted_switch_lap": pred_switch,
            "actual_switch_lap": act_switch,
            "n_predicted_switched": len(pred_switch),
            "n_actual_switched": len(act_switch),
            "mean_abs_switch_lap_error": (
                round(sum(abs(e) for e in errs) / len(errs), 2) if errs else None
            ),
            "predicted_second_wet_stop_lap": pred_second,
            "actual_second_wet_stop_lap": act_second,
            "n_predicted_second_wet_stops": len(pred_second),
            "n_actual_second_wet_stops": len(act_second),
        }
    return out


# ---------------------------------------------------------------------------
# Leave-one-race-out refit
# ---------------------------------------------------------------------------

def race_slug(race):
    """Race name to CSV file stem: '2025 Abu Dhabi Grand Prix' -> '2025-abu-dhabi-grand-prix'."""
    import unicodedata

    # File stems use plain ASCII: 'São Paulo' is stored as 'sao-paulo'.
    ascii_name = unicodedata.normalize("NFKD", race).encode("ascii", "ignore").decode("ascii")
    return ascii_name.lower().replace(" ", "-")


def circuit_of(race):
    """Circuit part of a race name: '2025 Monza' -> 'Monza'."""
    return race.split(" ", 1)[1] if " " in race else race


def leave_one_out_params(race, data_dir="data", model_path="results/strategy_model.json"):
    """Refit the LINEAR model without `race` and build RaceParams for it.

    This is a leave-one-out check, not a fully clean prediction, and the
    limits are stated, not hidden:

    - The held-out race has no fitted baseline: the linear model gives a
      race its baseline through its race coefficient, and a race left out
      of training has none. So the baseline is estimated from the race's
      own clean laps (median corrected lap, compound offset and wear
      removed), the way a future race's baseline would come from Friday
      practice pace. That part is in-sample by construction.
    - The wear slope is the median of the same circuit's fitted slopes
      in the other years (same-circuit history), or the global median
      slope if the circuit has no other year. The compound offsets are
      the measured global ones from strategy_model.json: they were
      measured on all races including the held-out one, so they are
      not out-of-sample for the offsets (the refit regression's own
      compound coefficients carry the HARD-fastest fit artefact and
      are not used).
    - Pit loss is NOT estimated here. Callers should use the same-circuit
      pit loss measured in other years, not the held-out race's own stops.

    Returns (RaceParams with in_training=False, info dict).
    """
    from . import features, models
    from .data import load_laps_csv, load_laps_csvs

    data_dir = Path(data_dir)
    model = json.loads(Path(model_path).read_text())
    held_out_file = data_dir / (race_slug(race) + ".csv")
    if not held_out_file.exists():
        raise FileNotFoundError(f"no CSV for {race!r} at {held_out_file}")
    other_files = sorted(p for p in data_dir.glob("*.csv") if p != held_out_file)
    raw = load_laps_csvs([str(p) for p in other_files])
    laps = features.clean_laps(raw)
    laps = features.fuel_correct_per_race(laps)
    races = sorted(laps["Race"].astype(str).unique())
    X, y = features.make_xy(laps, "corrected", races=races)
    fitted = models.fit_linear(X, y)
    coef = dict(zip(X.columns, fitted.coef_))
    intercept = float(fitted.intercept_)

    # Compound offsets are the measured global ones from the model
    # file (see measure_compound_offsets), NOT the refit regression's
    # compound coefficients: those carry the HARD-fastest fit
    # artefact. They were measured on all races including the held-out
    # one, so they are not out-of-sample for this race; the backtest
    # note discloses that, the same way it discloses the baseline.
    offsets = {
        c: round(float(model["compound_offset_s"][c]), 4) for c in COMPOUNDS
    }
    circuit = circuit_of(race)
    same_circuit_slopes = [
        float(v) for name, v in coef.items()
        if name.startswith("tyre_life_") and circuit_of(name[len("tyre_life_"):].replace("_", " ")) == circuit
    ]
    all_slopes = [float(v) for name, v in coef.items() if name.startswith("tyre_life_")]
    if same_circuit_slopes:
        slope = float(np.median(same_circuit_slopes))
        slope_source = f"median of same-circuit slopes in other years ({len(same_circuit_slopes)} races)"
    else:
        slope = float(np.median(all_slopes))
        slope_source = "global median slope (no other year at this circuit)"
    slope_used = max(slope, WEAR_FLOOR_S_PER_LAP)

    # Baseline from the held-out race's own clean laps.
    held = load_laps_csv(held_out_file)
    held_clean = features.fuel_correct_per_race(features.clean_laps(held))
    resid = (
        held_clean["corrected_s"]
        - held_clean["Compound"].map(offsets)
        - slope_used * held_clean["TyreLife"]
    )
    baseline = round(float(resid.median()), 3)
    total_laps = int(held["LapNumber"].max())
    params = RaceParams(
        race=race,
        baseline_corrected_s=baseline,
        wear_slope_raw=round(slope, 4),
        wear_slope_used=round(slope_used, 4),
        clipped=slope_used != slope,
        compound_offset_s=offsets,
        degradation_by_compound={},
        linear_mae_s=float(model["races"][race]["linear_mae_s"]) if race in model["races"] else float("nan"),
        total_laps=total_laps,
        in_training=False,
    )
    info = {
        "baseline_source": "median of held-out race's own clean laps (in-sample for baseline only)",
        "baseline_corrected_s": baseline,
        "wear_slope_source": slope_source,
        "wear_slope_raw": round(slope, 4),
        "wear_slope_used": round(slope_used, 4),
        "compound_offsets_source": "measured global offsets from strategy_model.json (measured on all races, including the held-out one)",
        "compound_offset_s": offsets,
        "races_in_refit": len(races),
    }
    return params, info
