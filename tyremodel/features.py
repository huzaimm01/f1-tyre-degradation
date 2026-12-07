"""Lap cleaning, fuel correction, features and train/test splitting."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

# A car gets quicker as fuel burns off. Roughly 0.03 s per lap is a commonly
# quoted figure; it varies by circuit, so treat it as an assumption.
FUEL_SECONDS_PER_LAP = 0.03


def clean_laps(laps):
    """Keep green-flag racing laps on dry tyres with a usable lap time."""
    df = laps.copy()
    if "Race" not in df:
        df["Race"] = "Unknown"
    df["Race"] = df["Race"].astype(str)
    df = df[df["PitInTime"].isna() & df["PitOutTime"].isna()]
    df = df[df["TrackStatus"].astype(str) == "1"]
    df = df[df["IsAccurate"].fillna(False).astype(bool)]
    df = df.dropna(subset=["LapTime", "Compound", "TyreLife", "Stint"])
    df = df[df["Compound"].isin(COMPOUNDS)].copy()
    df["lap_time_s"] = df["LapTime"].dt.total_seconds()
    # The race is part of the stint id: the same driver running stint 2 at
    # two different races is two different stints, not one group.
    df["stint_id"] = df["Race"] + "-" + df["Driver"] + "-" + df["Stint"].astype(int).astype(str)
    return df.reset_index(drop=True)


def fuel_correct(df, total_laps, seconds_per_lap=FUEL_SECONDS_PER_LAP):
    """Add `corrected_s`: lap time with the fuel-burn speed-up removed.

    The car is lighter on later laps, so we subtract the time gained per lap of
    fuel still to burn. The result is only meaningful up to a constant, which is
    fine because we compare laps within one race.
    """
    out = df.copy()
    out["corrected_s"] = out["lap_time_s"] - seconds_per_lap * (total_laps - out["LapNumber"])
    return out


def fuel_correct_per_race(df, seconds_per_lap=FUEL_SECONDS_PER_LAP):
    """Fuel-correct each race with that race's own total lap count.

    Races run different distances, so one shared total would correct every
    race by the wrong amount. Single-race input behaves exactly as before.
    """
    out = df.copy()
    out["corrected_s"] = float("nan")
    for _, group in out.groupby("Race"):
        total_laps = int(group["LapNumber"].max())
        out.loc[group.index, "corrected_s"] = (
            group["lap_time_s"] - seconds_per_lap * (total_laps - group["LapNumber"])
        )
    return out


def race_columns(races):
    """One feature column per race, named `race_<name>` with spaces as underscores."""
    return ["race_" + race.replace(" ", "_") for race in races]


def make_xy(df, target="corrected", races=None):
    """Build the feature matrix and target vector.

    With the fuel-corrected target only tyre age and compound are used. With the
    raw target the lap number is added so the model can pick up fuel burn itself.
    When more than one race is present, a one-hot race column is added per race:
    tracks run very different base lap times, so without it the model would
    predict the same lap time at Monza and at Suzuka. A race the model never
    saw in training has no column, so `predict` refuses it instead of guessing.
    """
    if races is None:
        races = sorted(df["Race"].astype(str).unique())
    multi_race = len(races) > 1
    if multi_race:
        # One tyre-life slope per race: tracks wear tyres differently, and a
        # single shared slope would be a compromise that fits neither (Monza's
        # slopes are positive, Suzuka's came out negative). Single-race input
        # keeps the original single tyre_life column.
        X = pd.DataFrame({
            f"tyre_life_{race.replace(' ', '_')}": (
                df["TyreLife"].astype(float).where(df["Race"].astype(str) == race, 0.0)
            )
            for race in races
        })
    else:
        X = pd.DataFrame({"tyre_life": df["TyreLife"].astype(float)})
    for compound in COMPOUNDS:
        X[compound.lower()] = (df["Compound"] == compound).astype(float)
    if target == "raw":
        X["lap_number"] = df["LapNumber"].astype(float)
        y = df["lap_time_s"]
    else:
        y = df["corrected_s"]
    if multi_race:
        for race, col in zip(races, race_columns(races)):
            X[col] = (df["Race"].astype(str) == race).astype(float)
    return X, y


def split_by_stint(df, test_size=0.25, seed=0):
    """Split so that all laps of a stint land on the same side.

    Laps within a stint are strongly correlated, so a random row split would
    leak information from the test set into training.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["stint_id"]))
    return df.iloc[train_idx], df.iloc[test_idx]
