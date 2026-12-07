"""Race conditions: safety car / VSC and rain.

The strategy layer predicts a race as if it runs green and dry. Real
races do not. A safety car bunches the field and makes a pit stop much
cheaper, so a stop that loses time under green can win time under the
safety car. Rain forces a switch to intermediate or wet tyres and
changes the pace. This module detects those events from a race CSV,
measures their effects from the data, and carries them into the
simulation so the prediction reacts when conditions change.

TrackStatus is a FastF1 bitmask string: 1 = green, 2 = yellow, 4 =
safety car, 5 = VSC, 6 = red flag. Values combine, so '124' means
green + yellow + safety car flags on that lap. A lap counts as a
safety-car lap when most drivers on it carry the flag.

Measured numbers (2023-2025 data, see the README):
- Pit loss under a safety car: median 11.75 s over 203 measured stops
  (green pit loss is ~25 s). A stop under the safety car costs about
  half as much, which is why the strategy search must re-evaluate pit
  windows when one comes out.
- VSC pit loss is not measured separately: only 20 clean VSC stops
  exist and their median is 0.0 s, which is not credible. VSC uses the
  safety-car pit loss and the README says so.
- Safety-car pace: median safety-car lap is ~28-42 s slower than a
  median green lap (same for every driver, so it never changes which
  strategy wins; it only keeps predicted total times comparable).
- Wet pace (fuel-corrected, median wet lap minus the driver's median
  dry lap): INTERMEDIATE +4.7 to +18.4 s/lap depending on the race
  (median of per-race medians 8.7 s), WET +14.5 to +20.2 s/lap
  (median of per-race medians 17.4 s). Wet pace is measured per race
  when the race has wet laps; otherwise the global median is used and
  labelled as a fallback. Wet predictions are low-confidence: the
  degradation model is unreliable on wet/mixed races.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import COMPOUNDS, FUEL_SECONDS_PER_LAP

WET_COMPOUNDS = ["INTERMEDIATE", "WET"]

# Fallbacks, measured across 2023-2025 (see the module docstring). Used
# only when a race has no measurable stops or wet laps of its own; the
# source is always labelled in the output.
FALLBACK_SC_PIT_LOSS_S = 11.75
FALLBACK_WET_DELTA_S = {"INTERMEDIATE": 8.7, "WET": 17.4}
# Median slicks-in-the-rain penalty across the three measured races
# (2023 Dutch +17.81, 2025 British +8.58, 2024 Canadian +5.61).
FALLBACK_SLICKS_PENALTY_S = 8.6
# Median safety-car pace delta across the measured races (2023
# Australian 28.22, 2025 Imola 36.99, 2023 Dutch 39.94, 2024 Chinese
# 40.13, 2023 Singapore 42.08, 2025 British 52.63).
FALLBACK_SC_PACE_DELTA_S = 40.0

# A lap counts as a safety-car / VSC / wet lap when more than this share
# of the drivers on it carry the flag or the wet tyre. A single driver
# can have a yellow flag or be on inters while the rest of the field is
# green and dry, so a majority (or a large share for wet tyres, where
# the field splits) is required.
FLAG_SHARE = 0.5
WET_SHARE = 0.3


def status_flags(status):
    """TrackStatus bitmask string -> set of flag characters."""
    return set(str(status))


def is_sc(status):
    """Safety-car flag present (bit 4)."""
    return "4" in status_flags(status)


def is_vsc(status):
    """Virtual safety-car flag present (bit 5)."""
    return "5" in status_flags(status)


def is_green(status):
    """Green flag only (no other flag set)."""
    return str(status) == "1"


def _group_consecutive(laps):
    """Sorted lap numbers -> [(start, end)] runs."""
    out = []
    for lap in sorted(laps):
        if out and lap == out[-1][1] + 1:
            out[-1] = (out[-1][0], lap)
        else:
            out.append((lap, lap))
    return out


def detect_events(laps):
    """Detect safety-car / VSC periods and rain from a race laps table.

    Safety car: laps where more than half the drivers on that lap carry
    the SC flag (4) or the VSC flag (5). Rain: laps where more than 30%
    of the field is on INTERMEDIATE or WET tyres. Rain level is heavy
    when any rain lap has more than 10% of the field on WET tyres, else
    light. Returns a dict with ``sc_periods`` as (start, end, kind)
    runs, ``rain_periods`` as (start, end) runs, ``rain_start_lap``
    (first rain lap, or None), ``rain_level`` ('light'/'heavy'/None),
    and ``wet_share_by_lap``.
    """
    df = laps.copy()
    sc_laps, vsc_laps = [], []
    wet_laps, wet_share_by_lap = [], {}
    for lap, g in df.groupby("LapNumber"):
        ts = g["TrackStatus"].astype(str)
        if ts.str.contains("4", regex=False).mean() > FLAG_SHARE:
            sc_laps.append(int(lap))
        elif ts.str.contains("5", regex=False).mean() > FLAG_SHARE:
            vsc_laps.append(int(lap))
        wet_share = float((~g["Compound"].isin(COMPOUNDS)).mean())
        wet_share_by_lap[int(lap)] = round(wet_share, 3)
        if wet_share > WET_SHARE:
            wet_laps.append(int(lap))
    sc_periods = [(s, e, "SC") for s, e in _group_consecutive(sc_laps)]
    sc_periods += [(s, e, "VSC") for s, e in _group_consecutive(vsc_laps)]
    sc_periods.sort()
    rain_periods = _group_consecutive(wet_laps)
    # Rain onset for strategy purposes: the race can have several wet
    # phases with drying in between, but this version models one wet
    # phase running to the end of the race (no drying). So the onset
    # is the start of the rain period that ends at the final lap, if
    # one exists (the race ends wet); otherwise the longest rain
    # period. A race whose rain is transient (wet then dry) is
    # flagged by the caller, not modelled.
    total_laps = int(df["LapNumber"].max()) if len(df) else 0
    rain_start = None
    if rain_periods:
        ending = [p for p in rain_periods if p[1] >= total_laps]
        if ending:
            rain_start = ending[0][0]
        else:
            rain_start = max(rain_periods, key=lambda p: p[1] - p[0] + 1)[0]
    rain_level = None
    if rain_start is not None:
        heavy = False
        for _, g in df[df["LapNumber"].isin(wet_laps)].groupby("LapNumber"):
            if (g["Compound"] == "WET").mean() > 0.1:
                heavy = True
                break
        rain_level = "heavy" if heavy else "light"
    return {
        "sc_periods": sc_periods,
        "rain_periods": rain_periods,
        "rain_start_lap": rain_start,
        "rain_level": rain_level,
        "wet_share_by_lap": wet_share_by_lap,
    }


def measure_sc_pit_loss(laps):
    """Pit loss for stops made under a safety car (or VSC).

    Same method as ``measure_pit_loss`` in strategy.py, but the
    reference lap is the driver's median safety-car-pace lap near the
    stop, not their green-pace lap: a stop under the safety car is
    cheap because the laps around it are slow, not because the stop
    itself is quick. Stops on laps 1-2 are dropped (race-start and
    red-flag restart artefacts, not safety-car stops). VSC stops are
    measured the same way and reported separately; there are too few
    of them for a credible median, so VSC uses the safety-car number
    and the caller must label that.
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    out = {}
    for flag, name in (("4", "sc"), ("5", "vsc")):
        losses = []
        for driver, g in df.groupby("Driver"):
            g = g.sort_values("LapNumber")
            flagged = g[g["TrackStatus"].astype(str).str.contains(flag, regex=False)]
            if len(flagged) == 0:
                continue
            for _, row in g[g["PitInTime"].notna()].iterrows():
                if pd.isna(row["lt"]) or int(row["LapNumber"]) <= 2:
                    continue
                out_rows = g[g["LapNumber"] == row["LapNumber"] + 1]
                if len(out_rows) == 0 or pd.isna(out_rows.iloc[0]["lt"]):
                    continue
                if flag not in str(row["TrackStatus"]):
                    continue
                near = flagged[
                    (flagged["LapNumber"] >= row["LapNumber"] - 8)
                    & (flagged["LapNumber"] <= row["LapNumber"] + 8)
                ]
                ref = near["lt"].median() if len(near) >= 3 else flagged["lt"].median()
                loss = float(row["lt"] + out_rows.iloc[0]["lt"] - 2 * ref)
                if 0.0 <= loss <= 40.0:
                    losses.append(loss)
        arr = np.array(losses) if losses else np.array([])
        out[name] = {
            "n_stops": len(losses),
            "median_s": round(float(np.median(arr)), 2) if len(arr) else None,
            "mean_s": round(float(np.mean(arr)), 2) if len(arr) else None,
            "min_s": round(float(arr.min()), 2) if len(arr) else None,
            "max_s": round(float(arr.max()), 2) if len(arr) else None,
        }
    return out


def measure_sc_pace_delta(laps):
    """How much slower a safety-car lap is than a green lap (seconds).

    Median safety-car lap minus median green lap, non-pit accurate
    laps only. The same for every driver, so it never changes which
    strategy wins; it only keeps predicted total times comparable to
    actual ones when a safety car was out. None when the race has too
    few safety-car laps to measure.
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    df = df[df["PitInTime"].isna() & df["PitOutTime"].isna() & df["lt"].notna()]
    sc = df[df["TrackStatus"].astype(str).str.contains("4", regex=False)]
    green = df[df["TrackStatus"].astype(str) == "1"]
    if len(sc) < 5 or len(green) < 20:
        return None
    return round(float(sc["lt"].median() - green["lt"].median()), 2)


def measure_wet_pace_deltas(laps):
    """Wet pace penalty per wet compound (seconds per lap).

    Median fuel-corrected wet lap minus the driver's median
    fuel-corrected dry lap, per wet compound. Fuel-corrected so the
    fuel load does not contaminate the comparison. Returns
    {compound: {"n_laps": n, "median_s": x, "mean_s": y}} for the wet
    compounds the race actually ran. A race with no wet laps returns
    an empty dict; callers fall back to FALLBACK_WET_DELTA_S.
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    total_laps = int(df["LapNumber"].max())
    df["corr"] = df["lt"] - FUEL_SECONDS_PER_LAP * (total_laps - df["LapNumber"])
    df = df[
        df["PitInTime"].isna()
        & df["PitOutTime"].isna()
        & df["lt"].notna()
        & df["IsAccurate"].fillna(False).astype(bool)
    ]
    dry = df[df["Compound"].isin(COMPOUNDS)]
    if len(dry) == 0:
        return {}
    ref = dry.groupby("Driver")["corr"].median()
    out = {}
    for compound in WET_COMPOUNDS:
        wet = df[df["Compound"] == compound]
        if len(wet) == 0:
            continue
        deltas = [
            row["corr"] - ref[row["Driver"]]
            for _, row in wet.iterrows()
            if row["Driver"] in ref
        ]
        if deltas:
            arr = np.array(deltas)
            out[compound] = {
                "n_laps": len(deltas),
                "median_s": round(float(np.median(arr)), 2),
                "mean_s": round(float(np.mean(arr)), 2),
            }
    return out


def measure_slicks_penalty(laps):
    """Pace penalty for staying on dry tyres after the rain starts.

    Median fuel-corrected lap time of dry-compound laps run on wet
    laps, minus the driver's median fuel-corrected dry lap. Slicks in
    the rain are much slower than intermediates (2023 Dutch: +17.81 s
    over 51 laps; 2025 British: +8.58 s over 22; 2024 Canadian: +5.61 s
    over 7), which is why the rain switch is forced rather than
    optional. Returns (median_s, n_laps) or (None, 0) when the race
    has too few dry-tyre laps on wet laps to measure.
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    total_laps = int(df["LapNumber"].max())
    df["corr"] = df["lt"] - FUEL_SECONDS_PER_LAP * (total_laps - df["LapNumber"])
    df = df[
        df["PitInTime"].isna()
        & df["PitOutTime"].isna()
        & df["lt"].notna()
        & df["IsAccurate"].fillna(False).astype(bool)
    ]
    events = detect_events(laps)
    wet_laps = set()
    for start, end in events["rain_periods"]:
        wet_laps.update(range(start, end + 1))
    if not wet_laps:
        return None, 0
    dry = df[df["Compound"].isin(COMPOUNDS)]
    if len(dry) == 0:
        return None, 0
    ref = dry.groupby("Driver")["corr"].median()
    slicks = df[df["LapNumber"].isin(wet_laps) & df["Compound"].isin(COMPOUNDS)]
    deltas = [
        row["corr"] - ref[row["Driver"]]
        for _, row in slicks.iterrows()
        if row["Driver"] in ref
    ]
    if len(deltas) < 5:
        return None, len(deltas)
    return round(float(np.median(deltas)), 2), len(deltas)


def wet_compound_for_level(level):
    """Wet compound for a rain level: light -> INTERMEDIATE, heavy -> WET."""
    return {"light": "INTERMEDIATE", "heavy": "WET"}.get(level)


@dataclass
class RaceConditions:
    """Safety-car / VSC periods and rain for one race, as a scenario.

    ``sc_periods`` is a list of (start_lap, end_lap, kind) with kind
    'SC' or 'VSC'. ``sc_pit_loss_s`` is the pit loss while a safety
    car or VSC is out (measured, or the global fallback). VSC uses the
    safety-car pit loss: too few clean VSC stops exist to measure it
    separately. ``sc_pace_delta_s`` is added to every lap run under a
    safety car or VSC. ``rain_start_lap`` is the first wet lap; from
    that lap to the end of the race the track is wet (no drying phase
    in this version) and the running compound is ``wet_compound`` at a
    pace penalty of ``wet_delta_s`` per lap. ``wet_delta_source``
    says where the wet pace number came from ('this race' or
    'global median fallback'). ``slicks_penalty_s`` is the pace
    penalty for staying out on dry tyres after the rain starts
    (measured, or the global fallback); it is what makes the rain
    switch forced rather than optional.
    """

    sc_periods: list = field(default_factory=list)
    sc_pit_loss_s: float | None = None
    sc_pace_delta_s: float = 0.0
    rain_start_lap: int | None = None
    rain_level: str | None = None
    wet_compound: str | None = None
    wet_delta_s: float | None = None
    wet_delta_source: str = ""
    slicks_penalty_s: float | None = None
    slicks_penalty_source: str = ""

    def sc_period_at(self, lap):
        """(start, end, kind) of the safety-car/VSC period containing lap, or None."""
        for start, end, kind in self.sc_periods:
            if start <= lap <= end:
                return (start, end, kind)
        return None

    def is_sc_lap(self, lap):
        """True when lap runs under a safety car or VSC."""
        return self.sc_period_at(lap) is not None

    def pit_loss_at(self, lap, green_loss_s):
        """Pit loss for a stop whose pit lap is `lap`.

        A stop under a safety car or VSC costs the safety-car pit
        loss, not the green one. Every other lap costs the green pit
        loss.
        """
        if self.is_sc_lap(lap) and self.sc_pit_loss_s is not None:
            return self.sc_pit_loss_s
        return green_loss_s

    def is_wet_lap(self, lap):
        """True when lap is at or after the rain start."""
        return self.rain_start_lap is not None and lap >= self.rain_start_lap

    def to_dict(self):
        return {
            "sc_periods": [list(p) for p in self.sc_periods],
            "sc_pit_loss_s": self.sc_pit_loss_s,
            "sc_pace_delta_s": self.sc_pace_delta_s,
            "rain_start_lap": self.rain_start_lap,
            "rain_level": self.rain_level,
            "wet_compound": self.wet_compound,
            "wet_delta_s": self.wet_delta_s,
            "wet_delta_source": self.wet_delta_source,
            "slicks_penalty_s": self.slicks_penalty_s,
            "slicks_penalty_source": self.slicks_penalty_source,
        }


def conditions_from_laps(laps):
    """Build RaceConditions from a race's own laps table.

    Detects safety-car/VSC periods and rain, measures the safety-car
    pit loss, safety-car pace delta, and wet pace deltas from the
    race. Falls back to the global medians when the race has too few
    safety-car stops or no wet laps, and labels the fallback in the
    returned object so the output can say where each number came
    from. Returns (RaceConditions, notes list).
    """
    events = detect_events(laps)
    notes = []
    cond = RaceConditions(
        sc_periods=events["sc_periods"],
        rain_start_lap=events["rain_start_lap"],
        rain_level=events["rain_level"],
    )
    if cond.sc_periods:
        sc_loss = measure_sc_pit_loss(laps)
        # A median from a handful of stops is noise, not a measurement
        # (2023 Dutch: 5 stops, median 4.50 s). Use the race's own
        # number only when at least 8 stops were measured; otherwise
        # the global median, labelled as a fallback.
        if sc_loss["sc"]["median_s"] is not None and sc_loss["sc"]["n_stops"] >= 8:
            cond.sc_pit_loss_s = sc_loss["sc"]["median_s"]
            notes.append(
                f"safety-car pit loss {cond.sc_pit_loss_s:.2f} s measured "
                f"from {sc_loss['sc']['n_stops']} stops in this race"
            )
        else:
            cond.sc_pit_loss_s = FALLBACK_SC_PIT_LOSS_S
            notes.append(
                f"safety-car pit loss {FALLBACK_SC_PIT_LOSS_S:.2f} s is the "
                "global median fallback (only "
                f"{sc_loss['sc']['n_stops']} measurable safety-car stops "
                "in this race)"
            )
        if sc_loss["vsc"]["n_stops"] >= 5 and sc_loss["vsc"]["median_s"] is not None:
            notes.append(
                f"VSC pit loss measured {sc_loss['vsc']['median_s']:.2f} s "
                f"over {sc_loss['vsc']['n_stops']} stops (not used: VSC "
                "uses the safety-car pit loss)"
            )
        else:
            notes.append(
                "VSC pit loss uses the safety-car pit loss: too few clean "
                f"VSC stops to measure separately ({sc_loss['vsc']['n_stops']} stops)"
            )
        delta = measure_sc_pace_delta(laps)
        if delta is not None:
            cond.sc_pace_delta_s = delta
            notes.append(f"safety-car laps run {delta:.2f} s slower than green laps")
        else:
            cond.sc_pace_delta_s = FALLBACK_SC_PACE_DELTA_S
            notes.append(
                f"safety-car pace delta {FALLBACK_SC_PACE_DELTA_S:.2f} s is "
                "the global median fallback (no measurable safety-car "
                "laps in this race)"
            )
    if cond.rain_start_lap is not None:
        cond.wet_compound = wet_compound_for_level(cond.rain_level)
        deltas = measure_wet_pace_deltas(laps)
        if cond.wet_compound in deltas:
            cond.wet_delta_s = deltas[cond.wet_compound]["median_s"]
            cond.wet_delta_source = (
                f"this race ({deltas[cond.wet_compound]['n_laps']} laps on "
                f"{cond.wet_compound})"
            )
        else:
            cond.wet_delta_s = FALLBACK_WET_DELTA_S[cond.wet_compound]
            cond.wet_delta_source = "global median fallback"
        notes.append(
            f"rain from lap {cond.rain_start_lap} ({cond.rain_level}): "
            f"{cond.wet_compound} at +{cond.wet_delta_s:.2f} s/lap "
            f"({cond.wet_delta_source})"
        )
        slicks, n_slicks = measure_slicks_penalty(laps)
        if slicks is not None:
            cond.slicks_penalty_s = slicks
            cond.slicks_penalty_source = f"this race ({n_slicks} dry-tyre laps on wet laps)"
        else:
            cond.slicks_penalty_s = FALLBACK_SLICKS_PENALTY_S
            cond.slicks_penalty_source = "global median fallback"
        notes.append(
            f"dry tyres in the rain run +{cond.slicks_penalty_s:.2f} s/lap "
            f"({cond.slicks_penalty_source})"
        )
    return cond, notes
