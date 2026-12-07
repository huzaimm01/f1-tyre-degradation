"""Metrics and plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

COLOURS = {"SOFT": "#d6402b", "MEDIUM": "#c98a00", "HARD": "#14202b"}


def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))


def degradation_rates(df, column="corrected_s"):
    """Seconds lost per lap of tyre age, from a straight-line fit per compound."""
    rates = {}
    for compound, group in df.groupby("Compound"):
        if group["TyreLife"].nunique() >= 3:
            slope = np.polyfit(group["TyreLife"], group[column], 1)[0]
            rates[compound] = round(float(slope), 4)
    return rates


def degradation_rates_by_race(df, column="corrected_s"):
    """Per-compound degradation rates, separately for each race.

    A pooled slope across races mixes tracks with different base lap times
    and wear, so it is only meaningful within one race.
    """
    return {race: degradation_rates(group, column) for race, group in df.groupby("Race")}


def mae_by_race(y_true, y_pred, races):
    """MAE per race, from a Series of race labels aligned with y_true."""
    scores = {}
    races = pd.Series(list(races)).reset_index(drop=True)
    y_true = pd.Series(list(y_true)).reset_index(drop=True)
    y_pred = pd.Series(list(y_pred)).reset_index(drop=True)
    for race, idx in races.groupby(races).groups.items():
        idx = list(idx)
        scores[race] = round(float(mean_absolute_error(y_true.iloc[idx], y_pred.iloc[idx])), 3)
    return scores


def plot_predicted_vs_actual(y_true, predictions, path):
    fig, axes = plt.subplots(1, len(predictions), figsize=(4 * len(predictions), 4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lo, hi = float(np.min(y_true)), float(np.max(y_true))
    for ax, (name, pred) in zip(axes, predictions.items()):
        ax.scatter(y_true, pred, s=12, alpha=0.6)
        ax.plot([lo, hi], [lo, hi], color="grey", linewidth=1)
        ax.set_title(f"{name} (MAE {mae(y_true, pred):.2f} s)")
        ax.set_xlabel("Actual lap time (s)")
    axes[0].set_ylabel("Predicted lap time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_degradation_ax(ax, df, column="corrected_s"):
    for compound, group in df.groupby("Compound"):
        ax.scatter(group["TyreLife"], group[column], s=10, alpha=0.5,
                   color=COLOURS.get(compound), label=compound)
        if group["TyreLife"].nunique() >= 3:
            slope, intercept = np.polyfit(group["TyreLife"], group[column], 1)
            xs = np.array([group["TyreLife"].min(), group["TyreLife"].max()])
            ax.plot(xs, slope * xs + intercept, color=COLOURS.get(compound))
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Fuel-corrected lap time (s)")
    ax.legend()


def plot_degradation(df, path, column="corrected_s"):
    races = sorted(df["Race"].astype(str).unique())
    if len(races) == 1:
        fig, ax = plt.subplots(figsize=(6, 4))
        _plot_degradation_ax(ax, df, column)
    else:
        # One panel per race: tracks differ too much to share an axis.
        fig, axes = plt.subplots(1, len(races), figsize=(6 * len(races), 4), sharey=True)
        for ax, race in zip(np.atleast_1d(axes), races):
            _plot_degradation_ax(ax, df[df["Race"] == race], column)
            ax.set_title(race)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
