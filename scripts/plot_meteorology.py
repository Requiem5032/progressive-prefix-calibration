"""Generate temperature/rainfall epi-week-history and epi-week-climatology
figures from the full-history data fetch_meteorology_history.py produces.

For each of the 10 fixed calibration locations, per variable (temperature,
rainfall), produces 4 figures:
  1. histogram.png       -- epi-week mean value across the full fetched
                             record (epi week on x, value on y), drawn as a line
  2. seasonal_std.png    -- mean-by-epi-week curve with a +/-1 SD band
  3. seasonal_95ci.png   -- same, with a +/-1.96 SD (95%) band
  4. epiweek_overlay.png -- every epi year drawn as its own line (epi week
                             1-53 on x), all overlaid on one axes

"Epi week"/"epi year" here is the same ISO 8601 week-date convention used
throughout the rest of the pipeline (Monday-start weeks, see
scripts/extract_opendengue.py's iso_year/iso_week columns) -- not pandas'
generic calendar-week resampling and not raw day-of-year.

Saved to code/results/figures/meteorology/{temperature,rainfall}/<LOC>/*.png.
(Until 2026-11-05 these went to code/analyze/meteorology/, outside the figure tree;
the 80 tracked copies there were removed when the default moved.)

Usage (run from code/, as a module so src/ stays importable):
    python -m scripts.plot_meteorology
"""

import argparse
import os

from scripts.figstyle import DPI

import matplotlib.pyplot as plt
import pandas as pd

from scripts.fetch_meteorology_history import LOCATIONS

VARIABLES = [
    ("temperature", "temperature_2m_mean", "Temperature (C)", "#d7191c"),
    ("rainfall", "rain_sum", "Rainfall (mm/day)", "#2c7bb6"),
]


def add_epiweek(df: pd.DataFrame) -> pd.DataFrame:
    """Attach ISO (iso_year, iso_week) columns, matching extract_opendengue.py."""
    iso = df["date"].dt.isocalendar()
    df = df.copy()
    df["iso_year"] = iso["year"]
    df["iso_week"] = iso["week"]
    return df


def plot_epiweek_history(weekly: pd.DataFrame, col: str, label: str, color: str,
                         title: str, save_path: str) -> None:
    weekly = weekly.sort_values(["iso_year", "iso_week"])
    x = weekly["iso_year"] + (weekly["iso_week"] - 1) / 52.0

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(x, weekly[col].to_numpy(), color=color, linewidth=0.6)
    ax.set_xlabel("Epi year")
    ax.set_ylabel(label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_epiweek_band(weekly: pd.DataFrame, col: str, sd_multiplier: float, label: str,
                      color: str, title: str, save_path: str) -> None:
    # weekly is already one row per (iso_year, iso_week); group across
    # years to get the mean/std for each epi week (1-52, occasionally 53).
    stats = weekly.groupby("iso_week")[col].agg(["mean", "std"]).reindex(range(1, 54))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(stats.index, stats["mean"], color=color, linewidth=1.5)
    ax.fill_between(
        stats.index,
        stats["mean"] - sd_multiplier * stats["std"],
        stats["mean"] + sd_multiplier * stats["std"],
        color=color, alpha=0.2,
    )
    ax.set_xlabel("Epi week")
    ax.set_ylabel(label)
    ax.set_title(title)
    ax.set_xlim(1, 53)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_epiweek_overlay(weekly: pd.DataFrame, col: str, label: str,
                         title: str, save_path: str) -> None:
    years = sorted(weekly["iso_year"].unique())
    cmap = plt.cm.viridis
    cnorm = plt.Normalize(vmin=min(years), vmax=max(years))

    fig, ax = plt.subplots(figsize=(9, 5))
    for yr in years:
        yr_data = weekly[weekly["iso_year"] == yr].sort_values("iso_week")
        ax.plot(yr_data["iso_week"], yr_data[col], color=cmap(cnorm(yr)),
                linewidth=0.8, alpha=0.6)

    ax.set_xlabel("Epi week")
    ax.set_ylabel(label)
    ax.set_title(title)
    ax.set_xlim(1, 53)
    ax.grid(True, alpha=0.3)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=cnorm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Epi year")
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot temperature/rainfall distribution and seasonal figures")
    ap.add_argument("--data-dir", type=str, default="data/opendengue/weather_full_history")
    # Every figure belongs under results/figures/ (CLAUDE.md); this script used to write to
    # analyze/meteorology/, outside the figure tree and outside figure_io's resolution control.
    ap.add_argument("--out-dir", type=str,
                    default=os.path.join("results", "figures", "meteorology"))
    args = ap.parse_args()

    for loc_dir, iso, admin1, _, _ in LOCATIONS:
        daily_path = f"{args.data_dir}/{loc_dir}/daily.csv"
        if not os.path.exists(daily_path):
            print(f"skip {loc_dir}: {daily_path} not found (run fetch_meteorology_history first)")
            continue

        df = add_epiweek(pd.read_csv(daily_path, parse_dates=["date"]))
        loc_label = f"{iso}/{admin1}" if admin1 != "NATIONAL" else iso
        year_span = f"{df['iso_year'].min()}-{df['iso_year'].max()}"

        for var_name, col, axis_label, color in VARIABLES:
            weekly = df.groupby(["iso_year", "iso_week"])[col].mean().reset_index()

            loc_out = f"{args.out_dir}/{var_name}/{loc_dir}"
            os.makedirs(loc_out, exist_ok=True)

            plot_epiweek_history(
                weekly, col, axis_label, color,
                f"{loc_label} {var_name} epi-week history ({year_span})",
                f"{loc_out}/histogram.png",
            )
            plot_epiweek_band(
                weekly, col, 1.0, axis_label, color,
                f"{loc_label} {var_name} epi-week average +/-1 SD ({year_span})",
                f"{loc_out}/seasonal_std.png",
            )
            plot_epiweek_band(
                weekly, col, 1.96, axis_label, color,
                f"{loc_label} {var_name} epi-week average, 95% band ({year_span})",
                f"{loc_out}/seasonal_95ci.png",
            )
            plot_epiweek_overlay(
                weekly, col, axis_label,
                f"{loc_label} {var_name}, every epi year overlaid ({year_span})",
                f"{loc_out}/epiweek_overlay.png",
            )
            print(f"{loc_dir}/{var_name}: wrote 4 figures -> {loc_out}/")

    print("\nDone.")
