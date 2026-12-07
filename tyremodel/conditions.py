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
- Pit loss under a safety car: median 16.52 s over 143 measured stops
  (green pit loss is ~25 s). A stop under the safety car costs about
  a third less, which is why the strategy search must re-evaluate pit
  windows when one comes out. The reference laps exclude the stop's
  own in-lap and out-lap: including the out-lap inflated the
  reference and understated the loss (the old method gave 11.75 s
  over 203 stops, with impossible per-race medians as low as 0.32 s).
- VSC pit loss cannot be measured from 2023-2025 data: no clean VSC
  stop exists once pit laps are excluded from the reference (the only
  VSC stops are at 2023 Dutch, where the 2-lap VSC left no clean
  reference lap, and 2024 Sao Paulo, 2 stops). VSC falls back to the
  safety-car number and the output says so. The measured-VSC path
  exists and is tested, but it never fires on this data.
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
- Drying: after the rain stops, the wet pace penalty shrinks by
  0.04-0.21 s/lap (measured as the slope of the per-lap median wet
  delta over the rain period: 2024 Canada -0.19, 2025 Britain -0.21,
  2025 Australia -0.04 s/lap). The field is back on majority slicks
  one lap after the detected rain period ends at every drying race,
  so the switch back to slicks is dated from the field, not from the
  rate; the rate is the supporting measurement. A race whose rain
  runs to the end never dries.
- Wet wear: the wear slope measured from wet laps is about zero
  (two-way demeaned, see ``measure_wet_wear_slope``: 2023 Dutch
  -0.00, 2024 Canada +0.00, 2025 Britain +0.00, 2024 Sao Paulo +0.01
  s/lap). A naive regression of wet lap time on tyre age gives
  -0.06 to -0.83 s/lap, but that is the drying track, not the tyres:
  lap times improve as the track dries faster than the tyres wear.
  Negative slopes clip to zero, as for dry wear.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import COMPOUNDS, FUEL_SECONDS_PER_LAP

WET_COMPOUNDS = ["INTERMEDIATE", "WET"]

# Fallbacks, measured across 2023-2025 (see the module docstring). Used
# only when a race has no measurable stops or wet laps of its own; the
# source is always labelled in the output.
FALLBACK_SC_PIT_LOSS_S = 16.52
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
    (first rain lap, or None), ``rain_end_lap`` (last lap of the
    modelled rain period, or None), ``dry_lap`` (first lap after the
    rain ends on which more than half the field is back on dry
    compounds, or None when the race ends wet), ``rain_level``
    ('light'/'heavy'/None), and ``wet_share_by_lap``.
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
    # phase (the one that ends at the final lap, or the longest one),
    # plus its drying phase: ``rain_end_lap`` is the last wet lap of
    # that phase and ``dry_lap`` is the first lap the field is back on
    # slicks. The early phase of a multi-phase wet race is not
    # modelled: the model assumes dry running before the onset.
    total_laps = int(df["LapNumber"].max()) if len(df) else 0
    rain_start = None
    rain_end = None
    if rain_periods:
        ending = [p for p in rain_periods if p[1] >= total_laps]
        if ending:
            chosen = ending[0]
        else:
            chosen = max(rain_periods, key=lambda p: p[1] - p[0] + 1)
        rain_start, rain_end = chosen
    # Drying: the first lap after the rain period ends on which more
    # than half the field is back on dry compounds. In 2023-2025 that
    # is always the lap right after the rain period ends (the field
    # switches as soon as the track takes slicks), so the drying phase
    # is dated from the field, not estimated. None when the rain runs
    # to the end of the race or the field never goes back to slicks.
    dry_lap = None
    if rain_end is not None and rain_end < total_laps:
        for lap, g in df[df["LapNumber"] > rain_end].groupby("LapNumber"):
            if float(g["Compound"].isin(COMPOUNDS).mean()) > 0.5:
                dry_lap = int(lap)
                break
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
        "rain_end_lap": rain_end,
        "dry_lap": dry_lap,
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
    measured the same way and reported separately.

    The reference laps exclude the stop's own in-lap and out-lap: the
    out-lap carries the stationary stop, so including it inflates the
    reference and understates the loss. With a 2-lap VSC the old
    reference was just the in-lap and out-lap, whose median is their
    mean, so the measured loss came out as exactly 0.0 s (2023 Dutch:
    10 of 18 VSC stops measured 0.0 s). A 0.0 s median from a short
    flagged period is that artefact, not a real measurement, so callers
    must check the median is positive before using it (see
    ``pick_vsc_pit_loss``).
    """
    df = laps.copy()
    df["lt"] = df["LapTime"].dt.total_seconds()
    out = {}
    for flag, name in (("4", "sc"), ("5", "vsc")):
        losses = []
        for driver, g in df.groupby("Driver"):
            g = g.sort_values("LapNumber")
            flagged = g[g["TrackStatus"].astype(str).str.contains(flag, regex=False)]
            # Reference laps only: a pit lap is not a pace lap. Without
            # this, a short flagged period leaves no clean reference.
            flagged = flagged[flagged["PitInTime"].isna() & flagged["PitOutTime"].isna()]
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
            # Per-stop losses, so a caller can pool stops across races
            # (the global fallback is the median over all stops, not
            # the median of per-race medians).
            "losses": [round(float(x), 2) for x in losses],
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


def pick_vsc_pit_loss(sc_loss, sc_pit_loss_s):
    """Pit loss to use for a stop under a VSC.

    ``sc_loss`` is the ``measure_sc_pit_loss`` output, ``sc_pit_loss_s``
    the safety-car pit loss already chosen for this race (measured or
    fallback). The VSC median is used only when at least 8 clean VSC
    stops were measured AND the median is positive. A 0.0 s median is
    not a measurement: with a 2-lap VSC the reference laps are the
    stop's own in-lap and out-lap, whose median is their mean, so the
    loss comes out as exactly 0.0 s. A real stop always costs the
    stationary time plus pit-lane transit, so 0.0 s is not credible.
    Otherwise the safety-car number is used and the source says so.
    Returns (pit_loss_s, source).
    """
    vsc = sc_loss["vsc"]
    if (
        vsc["median_s"] is not None
        and vsc["n_stops"] >= 8
        and vsc["median_s"] > 0.0
    ):
        return vsc["median_s"], (
            f"measured from {vsc['n_stops']} VSC stops in this race"
        )
    if vsc["n_stops"] >= 8 and vsc["median_s"] is not None:
        reason = (
            f"median {vsc['median_s']:.2f} s over {vsc['n_stops']} stops "
            "is not credible (a 2-lap VSC leaves the stop's own laps "
            "as the reference, so the loss measures 0.0 s)"
        )
    else:
        reason = (
            f"only {vsc['n_stops']} clean VSC stops in this race "
            "(need at least 8)"
        )
    return sc_pit_loss_s, f"safety-car pit loss fallback: {reason}"


def measure_drying_rate(laps, rain_start_lap, rain_end_lap):
    """How fast the wet pace penalty shrinks while the track dries.

    The per-lap median fuel-corrected wet delta (wet lap minus the
    driver's median dry lap) over the rain period, regressed on lap
    number. A negative slope is the track drying: the penalty shrinks
    by that many seconds per lap (2024 Canada -0.19, 2025 Britain
    -0.21, 2025 Australia -0.04 s/lap; 2023 Dutch +0.00, the rain kept
    falling). Returns (slope_s_per_lap, n_laps) or (None, 0) when the
    rain period has too few laps with wet running to fit.
    """
    if rain_start_lap is None or rain_end_lap is None:
        return None, 0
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
        return None, 0
    ref = dry.groupby("Driver")["corr"].median()
    wet = df[
        df["LapNumber"].between(rain_start_lap, rain_end_lap)
        & (~df["Compound"].isin(COMPOUNDS))
    ].copy()
    wet = wet[wet["Driver"].isin(ref.index)]
    if len(wet) == 0:
        return None, 0
    wet["delta"] = [row["corr"] - ref[row["Driver"]] for _, row in wet.iterrows()]
    per_lap = wet.groupby("LapNumber")["delta"].median()
    if len(per_lap) < 10:
        return None, len(per_lap)
    slope = float(np.polyfit(per_lap.index.to_numpy(float), per_lap.to_numpy(float), 1)[0])
    return round(slope, 3), len(per_lap)


def measure_wet_wear_slope(laps):
    """Wear slope measured from wet laps only, per wet compound.

    Fuel-corrected wet laps, non-pit and accurate only, regressed on
    tyre age after removing the common time trend: the per-lap median
    wet lap (which carries the drying track, fuel, and evolution) and
    each driver's own median. What is left varies with tyre age
    across drivers on the same lap, which is what identifies wear.
    Without that removal the slope is the drying track, not the tyres:
    a naive regression of wet lap time on tyre age gives -0.06 s/lap
    at 2023 Dutch, -0.31 at 2024 Canada, -0.22 at 2025 Britain, -0.83
    at 2023 Monaco, because lap times improve as the track dries
    faster than the tyres wear. The two-way demeaned slope is about
    zero everywhere it can be measured (2023 Dutch -0.00, 2024 Canada
    +0.00, 2025 Britain +0.00, 2024 Sao Paulo +0.01 s/lap). Returns
    {compound: {"n_laps": n, "slope_s": x}} for compounds with at
    least 20 wet laps and real age variation. Callers clip negative
    slopes to zero, as for dry wear: a negative rate is fit noise.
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
    out = {}
    for compound in WET_COMPOUNDS:
        wet = df[df["Compound"] == compound].copy()
        if len(wet) < 20:
            continue
        wet["r"] = wet["corr"] - wet.groupby("LapNumber")["corr"].transform("median")
        wet["r"] = wet["r"] - wet.groupby("Driver")["r"].transform("median")
        x = wet["TyreLife"].to_numpy(float)
        y = wet["r"].to_numpy(float)
        if x.std() < 0.5:
            continue
        slope = float(np.polyfit(x, y, 1)[0])
        out[compound] = {"n_laps": len(wet), "slope_s": round(slope, 4)}
    return out


def wet_compound_for_level(level):
    """Wet compound for a rain level: light -> INTERMEDIATE, heavy -> WET."""
    return {"light": "INTERMEDIATE", "heavy": "WET"}.get(level)


@dataclass
class RaceConditions:
    """Safety-car / VSC periods and rain for one race, as a scenario.

    ``sc_periods`` is a list of (start_lap, end_lap, kind) with kind
    'SC' or 'VSC'. ``sc_pit_loss_s`` is the pit loss while a safety
    car is out (measured, or the global fallback); ``vsc_pit_loss_s``
    is the pit loss while a VSC is out, measured separately when at
    least 8 clean VSC stops exist with a positive median, else the
    safety-car number, with the source in ``vsc_pit_loss_source``.
    ``sc_pace_delta_s`` is added to every lap run under a safety car
    or VSC. ``rain_start_lap`` is the first wet lap and
    ``rain_end_lap`` the last wet lap of the modelled rain period;
    ``dry_lap`` is the first lap after the rain ends on which more
    than half the field is back on dry compounds (None when the race
    ends wet). From the rain start the running compound is
    ``wet_compound`` at a pace penalty of ``wet_delta_s`` per lap
    (``wet_delta_by_compound`` holds the measured or fallback penalty
    per wet compound). ``wet_delta_source`` says where the wet pace
    number came from ('this race' or 'global median fallback').
    ``slicks_penalty_s`` is the pace penalty for staying out on dry
    tyres after the rain starts (measured, or the global fallback);
    it is what makes the rain switch forced rather than optional.
    ``drying_rate_s_per_lap`` is the measured rate at which the wet
    pace penalty shrinks while the track dries (negative means
    drying). ``wet_wear_slope_s`` is the wear slope measured from wet
    laps (clipped at zero; None when the race has no measurable wet
    laps, in which case wet stints use the dry slope and the source
    says so).
    """

    sc_periods: list = field(default_factory=list)
    sc_pit_loss_s: float | None = None
    vsc_pit_loss_s: float | None = None
    vsc_pit_loss_source: str = ""
    sc_pace_delta_s: float = 0.0
    rain_start_lap: int | None = None
    rain_end_lap: int | None = None
    dry_lap: int | None = None
    drying_rate_s_per_lap: float | None = None
    drying_rate_source: str = ""
    rain_level: str | None = None
    wet_compound: str | None = None
    wet_delta_s: float | None = None
    wet_delta_source: str = ""
    wet_delta_by_compound: dict = field(default_factory=dict)
    wet_wear_slope_s: float | None = None
    wet_wear_slope_raw_s: float | None = None
    wet_wear_slope_source: str = ""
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

    def pit_loss_for_kind(self, kind):
        """Pit loss for a stop under a safety car ('SC') or VSC ('VSC').

        VSC uses its own measured number when one exists, else the
        safety-car number (see ``vsc_pit_loss_source``).
        """
        if kind == "VSC" and self.vsc_pit_loss_s is not None:
            return self.vsc_pit_loss_s
        return self.sc_pit_loss_s

    def pit_loss_at(self, lap, green_loss_s):
        """Pit loss for a stop whose pit lap is `lap`.

        A stop under a safety car costs the safety-car pit loss, a
        stop under a VSC costs the VSC pit loss (measured separately,
        or the safety-car number when it could not be measured).
        Every other lap costs the green pit loss.
        """
        period = self.sc_period_at(lap)
        if period is not None:
            loss = self.pit_loss_for_kind(period[2])
            if loss is not None:
                return loss
        return green_loss_s

    def wet_delta_for(self, compound):
        """Wet pace penalty for a wet compound (measured, else fallback).

        The per-compound penalty when measured, else the race's wet
        penalty (the primary wet compound), else None.
        """
        if compound in self.wet_delta_by_compound:
            return self.wet_delta_by_compound[compound]
        return self.wet_delta_s

    def is_wet_lap(self, lap):
        """True when lap runs on a wet track.

        From the rain start until the track dries: when a drying lap
        was measured, laps at or after it run on slicks at dry pace,
        so they are not wet laps. When the rain runs to the end of
        the race there is no drying lap and every lap from the rain
        start is wet.
        """
        if self.rain_start_lap is None or lap < self.rain_start_lap:
            return False
        if self.dry_lap is not None and lap >= self.dry_lap:
            return False
        return True

    def to_dict(self):
        return {
            "sc_periods": [list(p) for p in self.sc_periods],
            "sc_pit_loss_s": self.sc_pit_loss_s,
            "vsc_pit_loss_s": self.vsc_pit_loss_s,
            "vsc_pit_loss_source": self.vsc_pit_loss_source,
            "sc_pace_delta_s": self.sc_pace_delta_s,
            "rain_start_lap": self.rain_start_lap,
            "rain_end_lap": self.rain_end_lap,
            "dry_lap": self.dry_lap,
            "drying_rate_s_per_lap": self.drying_rate_s_per_lap,
            "drying_rate_source": self.drying_rate_source,
            "rain_level": self.rain_level,
            "wet_compound": self.wet_compound,
            "wet_delta_s": self.wet_delta_s,
            "wet_delta_source": self.wet_delta_source,
            "wet_delta_by_compound": dict(self.wet_delta_by_compound),
            "wet_wear_slope_s": self.wet_wear_slope_s,
            "wet_wear_slope_raw_s": self.wet_wear_slope_raw_s,
            "wet_wear_slope_source": self.wet_wear_slope_source,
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
        rain_end_lap=events["rain_end_lap"],
        dry_lap=events["dry_lap"],
        rain_level=events["rain_level"],
    )
    if cond.sc_periods:
        sc_loss = measure_sc_pit_loss(laps)
        # A median from a handful of stops is noise, not a measurement
        # (2023 Dutch: 5 stops, median 5.89 s). Use the race's own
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
        # VSC is measured separately when the data supports it, else
        # it falls back to the safety-car number and says so.
        cond.vsc_pit_loss_s, cond.vsc_pit_loss_source = pick_vsc_pit_loss(
            sc_loss, cond.sc_pit_loss_s
        )
        notes.append(
            f"VSC pit loss {cond.vsc_pit_loss_s:.2f} s "
            f"({cond.vsc_pit_loss_source})"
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
        cond.wet_delta_by_compound = {
            c: (deltas[c]["median_s"] if c in deltas else FALLBACK_WET_DELTA_S[c])
            for c in WET_COMPOUNDS
        }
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
        if cond.dry_lap is not None:
            rate, n_rate = measure_drying_rate(
                laps, cond.rain_start_lap, cond.rain_end_lap
            )
            cond.drying_rate_s_per_lap = rate
            if rate is not None:
                cond.drying_rate_source = (
                    f"per-lap median wet delta over laps "
                    f"{cond.rain_start_lap}-{cond.rain_end_lap} ({n_rate} laps)"
                )
                notes.append(
                    f"drying: track dry enough for slicks from lap "
                    f"{cond.dry_lap} (rain ended lap {cond.rain_end_lap}); "
                    f"wet pace penalty shrank {rate:+.3f} s/lap while drying "
                    f"({cond.drying_rate_source})"
                )
            else:
                cond.drying_rate_source = "too few wet laps to measure"
                notes.append(
                    f"drying: track dry enough for slicks from lap "
                    f"{cond.dry_lap} (rain ended lap {cond.rain_end_lap}); "
                    "drying rate not measurable"
                )
        else:
            notes.append(
                "no drying: rain runs to the end of the race, the track "
                "stays wet"
            )
        # Wet wear, measured from wet laps, not the dry slope. A
        # negative measured slope clips to zero, as for dry wear.
        wet_slopes = measure_wet_wear_slope(laps)
        if cond.wet_compound in wet_slopes:
            raw = wet_slopes[cond.wet_compound]["slope_s"]
            cond.wet_wear_slope_raw_s = raw
            cond.wet_wear_slope_s = max(raw, 0.0)
            cond.wet_wear_slope_source = (
                f"this race ({wet_slopes[cond.wet_compound]['n_laps']} "
                f"laps on {cond.wet_compound})"
            )
            notes.append(
                f"wet wear slope {cond.wet_wear_slope_raw_s:+.4f} s/lap "
                f"measured from wet laps ({cond.wet_wear_slope_source}); "
                f"used {cond.wet_wear_slope_s:.4f} s/lap"
            )
        else:
            cond.wet_wear_slope_s = None
            cond.wet_wear_slope_source = (
                "not measured (too few wet laps on "
                f"{cond.wet_compound}); wet stints use the dry slope"
            )
            notes.append(f"wet wear slope {cond.wet_wear_slope_source}")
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
