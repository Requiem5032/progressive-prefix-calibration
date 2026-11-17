"""Quantify how much temperature/rainfall vary over the full Open-Meteo
history at the 10 calibration locations, and whether a fixed epi-week
climatological mean is a defensible stand-in for the real weather value.

Motivation: main.py's --climate variant is calibrated
retrospectively, so the actual observed temperature/rainfall for the
target year is always available. A genuine forward forecast would not
have that -- the future weather is unknown at prediction time. This
script measures, purely at the weather-data level (not by re-running any
ODE calibration), how much error that substitution would introduce:

  1. Trend  -- linear regression of each location's annual mean value
               against epi year, to catch long-term drift (e.g. warming).
  2. Variability -- per-epi-week coefficient of variation (SD/mean) across
               all years, and the SD of annual means.
  3. Mean-substitution error -- for every (epi year, epi week) actual
               value, its deviation from the all-years epi-week
               climatological mean, summarized as RMSE/MAE (absolute and
               as % of the location's overall mean).

Outputs:
  code/analyze/meteorology/summary_stats.csv
  code/analyze/meteorology/summary_relative_error.png
  code/analyze/meteorology/report.md

Usage (run from code/, as a module so src/ stays importable):
    python -m scripts.analyze_meteorology
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as spstats

from scripts.fetch_meteorology_history import EARLIEST_DATE, LOCATIONS
from scripts.plot_meteorology import VARIABLES, add_epiweek

MIN_WEEKS_FOR_FULL_YEAR = 50  # excludes 1940's and 2026's partial calendar-boundary years from trend/annual stats


def compute_trend(annual: pd.DataFrame, col: str) -> dict:
    res = spstats.linregress(annual["iso_year"], annual[col])
    return {
        "trend_per_decade": res.slope * 10,
        "trend_r_squared": res.rvalue ** 2,
        "trend_p_value": res.pvalue,
    }


def compute_variability(weekly: pd.DataFrame, annual: pd.DataFrame, col: str) -> dict:
    per_week = weekly.groupby("iso_week")[col].agg(["mean", "std"])
    per_week["cv"] = per_week["std"] / per_week["mean"].abs()
    return {
        "mean_epiweek_cv": per_week["cv"].mean(),
        "annual_mean_sd": annual[col].std(),
    }


def compute_mean_substitution_error(weekly: pd.DataFrame, col: str) -> dict:
    clim_mean = weekly.groupby("iso_week")[col].transform("mean")
    err = weekly[col] - clim_mean
    overall_mean = weekly[col].mean()
    rmse = float(np.sqrt((err ** 2).mean()))
    mae = float(err.abs().mean())
    return {
        "rmse": rmse,
        "mae": mae,
        "rmse_pct_of_mean": 100 * rmse / overall_mean,
        "mae_pct_of_mean": 100 * mae / overall_mean,
    }


def plot_summary_relative_error(summary: pd.DataFrame, save_path: str) -> None:
    locs = [loc_dir for loc_dir, *_ in LOCATIONS]
    temp = summary[summary["variable"] == "temperature"].set_index("location").reindex(locs)["rmse_pct_of_mean"]
    rain = summary[summary["variable"] == "rainfall"].set_index("location").reindex(locs)["rmse_pct_of_mean"]

    x = np.arange(len(locs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, temp, width, label="Temperature", color="#d7191c")
    ax.bar(x + width / 2, rain, width, label="Rainfall", color="#2c7bb6")
    ax.set_xticks(x)
    ax.set_xticklabels(locs, rotation=45, ha="right")
    ax.set_ylabel("Mean-substitution RMSE (% of overall mean)")
    ax.set_title("Error from using the epi-week climatological mean instead of the actual value")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: pd.DataFrame, save_path: str, year_span: str) -> None:
    lines = [
        "# Meteorology Analysis: Interannual Variability and Mean-Substitution Error",
        "",
        f"Full Open-Meteo archive history ({year_span}) for the 10 fixed calibration locations "
        "(see main.py's LOCATIONS_10LOCATIONS_2YEARS). Figures and cached daily data "
        "produced by fetch_meteorology_history.py and plot_meteorology.py.",
        "",
        "## Method",
        "",
        "- **Trend**: linear regression of each location's annual mean value against epi year "
        f"(years with < {MIN_WEEKS_FOR_FULL_YEAR} epi weeks of data -- the partial start/end of the "
        "fetched record -- are excluded so a partial year doesn't bias the slope).",
        "- **Variability**: per-epi-week coefficient of variation (SD / mean, across all years at that "
        "epi week), averaged over the 52/53 epi weeks; and the SD of annual means, as a second, "
        "coarser variability measure.",
        "- **Mean-substitution error**: for every (epi year, epi week) actual value, its deviation from "
        "the all-years epi-week climatological mean, summarized as RMSE/MAE in the variable's own "
        "units and as a percentage of the location's overall mean. This is the error a forward "
        "forecast would eat if it used the historical climatological mean as a stand-in for weather "
        "it cannot actually observe yet -- measured at the weather-covariate level, not by re-running "
        "any ODE calibration.",
        "",
        "## Summary",
        "",
        "| Location | Variable | Trend (/decade) | Trend R² | Trend p | Mean epi-week CV | RMSE | RMSE (% of mean) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['location']} | {row['variable']} | {row['trend_per_decade']:.3f} | "
            f"{row['trend_r_squared']:.3f} | {row['trend_p_value']:.3f} | {row['mean_epiweek_cv']:.3f} | "
            f"{row['rmse']:.3f} | {row['rmse_pct_of_mean']:.1f}% |"
        )

    temp = summary[summary["variable"] == "temperature"]
    rain = summary[summary["variable"] == "rainfall"]
    n_sig_temp_trend = int((temp["trend_p_value"] < 0.05).sum())
    n_sig_rain_trend = int((rain["trend_p_value"] < 0.05).sum())

    lines += [
        "",
        "## Findings",
        "",
        f"- **Trend**: {n_sig_temp_trend}/10 locations show a statistically significant (p<0.05) "
        f"temperature trend over {year_span}; {n_sig_rain_trend}/10 show one for rainfall. "
        "See `summary_stats.csv` for per-location slopes and `histogram.png` under each location "
        "for the raw epi-week series.",
        f"- **Temperature** mean-substitution RMSE averages {temp['rmse_pct_of_mean'].mean():.1f}% of "
        f"each location's mean temperature (range {temp['rmse_pct_of_mean'].min():.1f}-"
        f"{temp['rmse_pct_of_mean'].max():.1f}%) -- the epi-week climatological mean tracks the actual "
        "seasonal cycle closely at every location.",
        f"- **Rainfall** mean-substitution RMSE averages {rain['rmse_pct_of_mean'].mean():.1f}% of each "
        f"location's mean rainfall (range {rain['rmse_pct_of_mean'].min():.1f}-"
        f"{rain['rmse_pct_of_mean'].max():.1f}%) -- far noisier; a fixed climatological mean is a much "
        "weaker stand-in for any single actual week's rainfall than it is for temperature.",
        "- **Practical implication**: for a prospective forecast (no future weather available), "
        "substituting the epi-week climatological mean as the temperature forcing input looks "
        "defensible on the weather data alone; doing the same for rainfall forcing would inject "
        "substantially more error into the covariate itself, before it even reaches the ODE. "
        "This analysis only characterizes the weather covariate's own predictability -- it does not "
        "measure how that error propagates through calibration or the model's output; the corrected-"
        "constants refit tracked in wiki/synthesis/gaps.md #23 is the relevant next step for that.",
        "",
        "See `summary_relative_error.png` for a per-location comparison, and each location's "
        "`epiweek_overlay.png` / `seasonal_std.png` for the underlying year-to-year spread.",
        "",
    ]
    with open(save_path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Analyze interannual variability and mean-substitution error in the meteorology data")
    ap.add_argument("--data-dir", type=str, default="data/opendengue/weather_full_history")
    ap.add_argument("--out-dir", type=str, default="analyze/meteorology")
    args = ap.parse_args()

    rows = []
    # Headline range uses the requested start year, not the observed iso_year
    # min: 3 of the 10 locations sit east of UTC, so Open-Meteo's
    # timezone="auto" shifts their local calendar day back by one, landing
    # 1940-01-01 UTC in ISO week 52 of 1939 for those locations only -- a
    # harmless per-location boundary artifact, not a real earliest-data date.
    min_year = pd.Timestamp(EARLIEST_DATE).year
    max_year = None

    for loc_dir, iso, admin1, _, _ in LOCATIONS:
        daily_path = f"{args.data_dir}/{loc_dir}/daily.csv"
        if not os.path.exists(daily_path):
            print(f"skip {loc_dir}: {daily_path} not found (run fetch_meteorology_history first)")
            continue

        df = add_epiweek(pd.read_csv(daily_path, parse_dates=["date"]))
        max_year = df["iso_year"].max() if max_year is None else max(max_year, df["iso_year"].max())

        for var_name, col, _, _ in VARIABLES:
            weekly = df.groupby(["iso_year", "iso_week"])[col].mean().reset_index()

            year_counts = weekly.groupby("iso_year").size()
            full_years = year_counts[year_counts >= MIN_WEEKS_FOR_FULL_YEAR].index
            annual = weekly[weekly["iso_year"].isin(full_years)].groupby("iso_year")[col].mean().reset_index()

            row = {"location": loc_dir, "variable": var_name}
            row.update(compute_trend(annual, col))
            row.update(compute_variability(weekly, annual, col))
            row.update(compute_mean_substitution_error(weekly, col))
            rows.append(row)

        print(f"{loc_dir}: analyzed")

    summary = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    summary.to_csv(f"{args.out_dir}/summary_stats.csv", index=False)
    plot_summary_relative_error(summary, f"{args.out_dir}/summary_relative_error.png")
    write_report(summary, f"{args.out_dir}/report.md", f"{min_year}-{max_year}")

    print(f"\nWrote {args.out_dir}/summary_stats.csv, summary_relative_error.png, report.md")
