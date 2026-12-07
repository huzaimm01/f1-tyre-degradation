"""Load race laps from tif1 or from CSV files.

tif1 reads timing data that was generated with FastF1 and published as
static files on a public CDN, so no F1TV account or sign-in is needed.
Its session/laps API mirrors FastF1's, including the lap columns used here.

CSV files use the same columns, so a laps table exported from FastF1 or
tif1 (`laps.to_csv("2024-monza.csv", index=False)`) loads directly, and a
hand-built CSV only needs the required columns below.
"""
from pathlib import Path

import pandas as pd

LAP_COLUMNS = [
    "Driver", "LapNumber", "LapTime", "Stint", "Compound", "TyreLife",
    "PitInTime", "PitOutTime", "TrackStatus", "IsAccurate",
]

# Columns a CSV must have. Everything else in LAP_COLUMNS is optional and
# defaults to the "keep this lap" value when it is missing.
REQUIRED_CSV_COLUMNS = ["Driver", "LapNumber", "LapTime", "Stint", "Compound", "TyreLife"]


def load_laps(year, event, cache_dir="cache"):
    """Return every lap of a race as a DataFrame, using a local cache."""
    import tif1

    # tif1 loads lazily and caches in ~/.cache/tif1 by default; cache_dir is
    # kept for compatibility with the old FastF1 loader and is not used.
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    session = tif1.get_session(year, event, "R")
    laps = session.laps[LAP_COLUMNS].copy()
    # tif1 returns Driver/Compound/TrackStatus as categoricals; FastF1
    # returned plain strings, which the cleaning code expects.
    for col in ("Driver", "Compound", "TrackStatus"):
        laps[col] = laps[col].astype(str)
    laps["Race"] = f"{year} {event}"
    return laps


def _parse_lap_time(series):
    """LapTime as a timedelta, from either a timedelta string or seconds."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_timedelta(series, unit="s")
    return pd.to_timedelta(series)


def _parse_optional_time(series):
    """PitInTime/PitOutTime as timedeltas; blanks become NaT."""
    return pd.to_timedelta(series, errors="coerce")


def load_laps_csv(path):
    """Return the laps in one CSV file as a DataFrame.

    The file needs Driver, LapNumber, LapTime, Stint, Compound and TyreLife.
    LapTime may be a timedelta string ("0 days 00:01:21.123000", as written
    by `laps.to_csv`) or seconds as a number. A Race column names the race;
    without one the file name (without the extension) is used, so
    `2024-suzuka.csv` becomes the race "2024-suzuka".
    """
    path = Path(path)
    raw = pd.read_csv(path)
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")
    laps = raw.copy()
    laps["LapTime"] = _parse_lap_time(laps["LapTime"])
    for col in ("PitInTime", "PitOutTime"):
        laps[col] = _parse_optional_time(laps[col]) if col in laps else pd.NaT
    if "TrackStatus" not in laps:
        laps["TrackStatus"] = "1"
    if "IsAccurate" not in laps:
        laps["IsAccurate"] = True
    for col in ("Driver", "Compound", "TrackStatus"):
        laps[col] = laps[col].astype(str)
    laps["IsAccurate"] = laps["IsAccurate"].fillna(False).astype(bool)
    if "Race" in laps and laps["Race"].notna().any():
        laps["Race"] = laps["Race"].fillna(path.stem).astype(str)
    else:
        laps["Race"] = path.stem
    return laps


def load_laps_csvs(paths):
    """Return the laps in several CSV files, one race per file (or per Race value)."""
    frames = [load_laps_csv(p) for p in paths]
    return pd.concat(frames, ignore_index=True)


def laps_to_csv(laps, path):
    """Write a laps DataFrame to CSV in the format `load_laps_csv` reads."""
    laps.to_csv(path, index=False)
    return Path(path)
