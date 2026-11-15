"""Trough-to-trough windows for the 20 location-years of main.py, plus matching calendar windows.

A calendar-year design cuts every season at ISO week 1 (calendar-year windows, extract_opendengue.extract_windows).
Where a location's epidemic spans the turn of the year, such a window can start on the tail of the
previous season. This script re-cuts each of main.py's 20 location-years at its location's typical
trough instead:

  trough week   -- per location, the ISO week with the lowest mean share of the year's cases over the
                   calendar windows of the years BEFORE the season (causal: no later year is used)
  window        -- 52 weeks starting at that trough week, in the year before or of the season, chosen
                   so that it contains the calendar season's peak week (raw cases)
  cases         -- concatenated from the existing calendar windows (data/opendengue/trajectories*.npz),
                   so both window types share one case series (week 53 already merged into week 52)
  norm_inc      -- normalize_windows' running mean with prior_count 4, its prior the median of the
                   location's calendar-window means of the years before the window's start year
  weather       -- weekly temperature / rain from data/opendengue/weather_full_history/*/daily.csv,
                   aggregated by extract_opendengue_weather.slice_window_weekly

The calendar windows (start at ISO week 1 of the season) are rebuilt the same way, so a comparison
of the two differs only in where the season is cut. Writes data/opendengue/windows_{trough,calendar}/
{metadata.csv, trajectories.npz}, read by `python main.py --windows {trough,calendar}`, and
results/analysis/trough_windows/windows.csv and results/figures/trough_windows/windows.png.

    python -m scripts.build_trough_windows
"""
import datetime
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import LOCATIONS_10LOCATIONS_2YEARS
from scripts.extract_opendengue_weather import slice_window_weekly
from scripts.figure_io import DPI, figure_path

DATA = "data/opendengue"
HIST = os.path.join(DATA, "weather_full_history")
OUT_FIG = os.path.join("results", "analysis", "trough_windows")
PRIOR_COUNT = 4.0  # scripts/extract_opendengue.normalize_windows
N = 52


def calendar_series(iso, admin1, scale):
    """{iso_year: 52-week raw cases} of every calendar window of one location."""
    suffix = "_admin0" if scale == "admin0" else ""
    meta = pd.read_csv(f"{DATA}/metadata{suffix}.csv")
    npz = np.load(f"{DATA}/trajectories{suffix}.npz", allow_pickle=True)
    sub = meta[(meta["iso"] == iso) & (meta["admin1"] == admin1)]
    return {int(r.iso_year): np.asarray(npz["cases"][i], dtype=np.float64) for i, r in sub.iterrows()}


def trough_week(series, year):
    """1-based ISO week with the lowest mean share of the year's cases, over the years before `year`."""
    shares = [c / np.nansum(c) for y, c in series.items() if y < year]
    return int(np.nanargmin(np.nanmean(shares, axis=0))) + 1, len(shares)


def window_cases(series, start_year, start_week):
    """52 weeks from ISO week `start_week` of `start_year`, across the year boundary if needed."""
    first = series[start_year][start_week - 1:]
    if start_week == 1:
        return first.copy()
    if start_year + 1 not in series:
        raise ValueError(f"no calendar window for {start_year + 1}")
    return np.concatenate([first, series[start_year + 1][:start_week - 1]])


def normalize(cases, series, start_year):
    past = [np.nanmean(c) for y, c in series.items() if y < start_year]
    prior = max(np.median(past), 1.0)
    cum = np.cumsum(np.where(np.isnan(cases), 0.0, cases))
    running_mean = (PRIOR_COUNT * prior + cum) / (PRIOR_COUNT + np.arange(1, len(cases) + 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = cases / np.maximum(running_mean, 0.01)
    return np.where(np.isnan(norm) | np.isinf(norm), 1.0, norm), float(prior)


def weekly_weather(iso, admin1, start):
    folder = iso if admin1 == "NATIONAL" else f"{iso}_{admin1.replace(' ', '_')}"
    daily = pd.read_csv(os.path.join(HIST, folder, "daily.csv"), parse_dates=["date"])
    wk = slice_window_weekly(daily, start)
    temp = wk["temperature_2m_mean"].ffill().to_numpy()
    rain = wk["rain_mean"].ffill().to_numpy()
    if np.isnan(temp).any() or np.isnan(rain).any():
        raise ValueError(f"missing weather from {start.date()}")
    return temp, rain


def build():
    rows = {"trough": [], "calendar": []}
    arrays = {k: {"cases": [], "norm_inc": [], "prior_means": [], "temperature_2m_mean": [], "rain_mean": []}
              for k in rows}
    for iso, admin1, year, scale in LOCATIONS_10LOCATIONS_2YEARS:
        series = calendar_series(iso, admin1, scale)
        tw, n_years = trough_week(series, year)
        peak = int(np.nanargmax(series[year]))  # 0-based calendar week of the season's peak
        start_year = year if peak >= tw - 1 else year - 1
        try:
            window_cases(series, start_year, tw)
        except (KeyError, ValueError) as e:
            print(f"skip {iso}/{admin1}/{year}: trough window from {start_year} week {tw} unavailable ({e})")
            continue
        for kind, (sy, sw) in {"trough": (start_year, tw), "calendar": (year, 1)}.items():
            cases = window_cases(series, sy, sw)
            norm, prior = normalize(cases, series, sy)
            start = pd.Timestamp(datetime.date.fromisocalendar(sy, sw, 1))
            temp, rain = weekly_weather(iso, admin1, start)
            peak_in_window = int(np.nanargmax(cases)) + 1
            rows[kind].append(dict(iso=iso, admin1=admin1, iso_year=year, scale=scale, start_year=sy,
                                   start_week=sw, start_date=start.date(), trough_week=tw,
                                   n_trough_years=n_years, peak_week=peak_in_window,
                                   total_cases=float(np.nansum(cases)), prior_val=prior))
            for key, val in [("cases", cases), ("norm_inc", norm), ("prior_means", prior),
                             ("temperature_2m_mean", temp), ("rain_mean", rain)]:
                arrays[kind][key].append(val)

    for kind in rows:
        out = os.path.join(DATA, f"windows_{kind}")
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(rows[kind]).to_csv(os.path.join(out, "metadata.csv"), index=False)
        np.savez_compressed(os.path.join(out, "trajectories.npz"),
                            **{k: np.array(v, dtype=object if k != "prior_means" else np.float64)
                               for k, v in arrays[kind].items()})

    os.makedirs(OUT_FIG, exist_ok=True)
    cal, tro = pd.DataFrame(rows["calendar"]), pd.DataFrame(rows["trough"])
    table = cal[["iso", "admin1", "iso_year", "peak_week"]].rename(columns={"peak_week": "calendar_peak_week"})
    table["trough_week"] = tro["trough_week"]
    table["n_trough_years"] = tro["n_trough_years"]
    table["trough_start"] = tro["start_date"].astype(str)
    table["trough_peak_week"] = tro["peak_week"]
    table["shift_weeks"] = [(pd.Timestamp(t) - pd.Timestamp(c)).days // 7
                            for t, c in zip(tro["start_date"], cal["start_date"])]
    table.to_csv(os.path.join(OUT_FIG, "windows.csv"), index=False)
    print(table.to_string(index=False))
    plot(rows, arrays)


def plot(rows, arrays):
    """Weekly normalized incidence of each location-year in both windows, on one time axis."""
    n = len(rows["trough"])
    fig, axes = plt.subplots((n + 3) // 4, 4, figsize=(14, 13), constrained_layout=True)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for i, ax in enumerate(axes.flat[:n]):
        for kind, color in [("calendar", "#888888"), ("trough", "#2a78d6")]:
            start = pd.Timestamp(rows[kind][i]["start_date"])
            dates = [start + pd.Timedelta(weeks=k) for k in range(N)]
            ax.plot(dates, arrays[kind]["norm_inc"][i], color=color, lw=1.4,
                    label=f"{kind} (from week {rows[kind][i]['start_week']})")
        r = rows["trough"][i]
        ax.set_title(f"{r['iso']} {r['admin1'].title() if r['admin1'] != 'NATIONAL' else ''} {r['iso_year']}"
                     f"  (trough wk {r['trough_week']}, {r['n_trough_years']} yrs)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False)
    fig.supylabel("normalized incidence")
    path = figure_path("trough_windows", "windows.png")
    fig.savefig(path, dpi=DPI)
    print(f"wrote {path}")


if __name__ == "__main__":
    build()
