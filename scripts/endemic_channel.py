"""Endemic channel (endemic corridor) for the 20 location-years of main.py.

For each location-year Y, the channel of a calendar year is built from the weekly cases of every
earlier ISO year at the same location (quartiles per ISO week: Q1, median, Q3; the quartile variant
of Bortman's corridor). With fewer than MIN_REF earlier years, the channel is not used. An epidemic episode starts at the first of PERSIST
consecutive weeks above Q3 and ends at the first of PERSIST consecutive weeks back at or below Q3.
The scan is causal: weeks of year Y-1 are judged against a channel built from years before Y-1,
weeks of Y against years before Y, and weeks of Y+1 (only used to find an episode's end) against
years before Y+1. The episode containing the calendar-year peak of Y is that season's epidemic.

Reference years come from the raw OpenDengue weekly rows (data/opendengue/Temporal_extract_V1_3.zip),
not from the calendar-year windows, which drop years with < 100 cases -- the quiet years a
channel needs. Series are built as in extract_opendengue (admin1: the region's own total where it
reports one, else the sum of its district rows -- load_weekly_data drops district rows under a
region total; admin0: S_res == 'Admin0'), Sunday dates shifted to Monday, week 53 merged into week 52.
A reference year needs at least MIN_WEEKS observed weeks.

Writes results/analysis/endemic_channel/channel.csv and results/figures/endemic_channel/calendar_years.png.

    python -m scripts.endemic_channel
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import LOCATIONS_10LOCATIONS_2YEARS
from scripts.extract_opendengue import load_weekly_data
from scripts.extract_opendengue_admin0 import load_weekly_admin0_data
from scripts.figure_io import DPI, figure_path

OUT = os.path.join("results", "analysis", "endemic_channel")
MIN_REF = 5     # fewer earlier years -> the channel cannot be used (all earlier years are used otherwise)
MIN_WEEKS = 48  # observed weeks for a year to serve as reference
PERSIST = 2     # consecutive weeks above / below Q3 to start / end an episode


def yearly_series(weekly, iso, admin1, scale):
    """{iso_year: 52 raw weekly cases (NaN = not reported)} for one location, all years."""
    if scale == "admin0":
        g = weekly[weekly["ISO_A0"] == iso]
    else:
        g = weekly[(weekly["ISO_A0"] == iso) & (weekly["adm_1_name"] == admin1)]
    g = g.groupby("date", as_index=False)["dengue_total"].sum()
    cal = g["date"].dt.isocalendar()
    out = {}
    for year, rows in g.groupby(cal["year"].values):
        cases = np.full(53, np.nan)
        cases[cal.loc[rows.index, "week"].values.astype(int) - 1] = rows["dengue_total"].values
        if not np.isnan(cases[52]):  # 53-week year: merge week 53 into 52, as extract_opendengue
            cases[51] = np.nansum([cases[51], cases[52]])
        out[int(year)] = cases[:52]
    return out


def channel(series, before):
    """Q1, median, Q3 per ISO week from every year < `before`; also the years used."""
    refs = [y for y in sorted(series) if y < before and np.sum(~np.isnan(series[y])) >= MIN_WEEKS]
    if not refs:
        return None, refs
    stack = np.vstack([series[y] for y in refs])
    return np.nanpercentile(stack, [25, 50, 75], axis=0), refs


def scan(series, year):
    """Weeks from Y-1 week 27 to Y+1 week 26 with cases and the causal Q1/median/Q3 of each week."""
    weeks = []
    for y, wk_range in [(year - 1, range(26, 52)), (year, range(52)), (year + 1, range(26))]:
        ch, refs = channel(series, y)
        cases = series.get(y, np.full(52, np.nan))
        for w in wk_range:
            q = ch[:, w] if len(refs) >= MIN_REF else (np.nan, np.nan, np.nan)
            weeks.append(dict(year=y, week=w + 1, cases=cases[w], q1=q[0], med=q[1], q3=q[2],
                              n_ref=len(refs)))
    return pd.DataFrame(weeks)


def episodes(df):
    """(start, end) row indices of runs above Q3, with PERSIST-week start and end rules."""
    above = (df["cases"] > df["q3"]).to_numpy()
    eps, i, n = [], 0, len(df)
    while i <= n - PERSIST:
        if above[i:i + PERSIST].all():
            j = i + PERSIST
            while j <= n - PERSIST and not (~above[j:j + PERSIST]).all():
                j += 1
            eps.append((i, min(j - 1, n - 1)))
            i = j
        else:
            i += 1
    return eps


def main():
    raw = {"admin1": load_weekly_data(), "admin0": load_weekly_admin0_data()}
    rows, panels = [], []
    for iso, admin1, year, scale in LOCATIONS_10LOCATIONS_2YEARS:
        series = yearly_series(raw[scale], iso, admin1, scale)
        df = scan(series, year)
        season = df[df["year"] == year]
        peak_idx = int(season["cases"].idxmax())
        eps = episodes(df)
        hit = [e for e in eps if e[0] <= peak_idx <= e[1]]
        _, refs = channel(series, year)
        row = dict(iso=iso, admin1=admin1, year=year, n_ref=len(refs),
                   ref_years=" ".join(map(str, refs)),
                   peak_week=int(df.loc[peak_idx, "week"]), peak_cases=float(df.loc[peak_idx, "cases"]),
                   peak_q3=float(df.loc[peak_idx, "q3"]))
        if hit:
            s, e = hit[0]
            row.update(onset_year=int(df.loc[s, "year"]), onset_week=int(df.loc[s, "week"]),
                       onset_shift_weeks=s - 26,  # weeks relative to ISO week 1 of Y (negative = year before)
                       end_year=int(df.loc[e, "year"]), end_week=int(df.loc[e, "week"]),
                       duration_weeks=e - s + 1,
                       onset_censored=bool(s == 0),  # above Q3 since the scan's first week (Y-1 week 27)
                       end_censored=bool(e == len(df) - 1 or np.isnan(df.loc[e:, "cases"]).any()))
        row["status"] = (f"too few earlier years (< {MIN_REF})" if len(refs) < MIN_REF else
                         "epidemic" if hit else "no epidemic (peak within channel)")
        rows.append(row)
        panels.append((f"{iso} {admin1.title() if admin1 != 'NATIONAL' else ''} {year}".replace("  ", " "),
                       df, hit[0] if hit else None))

    os.makedirs(OUT, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "channel.csv"), index=False)
    cols = ["iso", "admin1", "year", "n_ref", "status", "onset_year", "onset_week", "onset_shift_weeks",
            "onset_censored", "end_year", "end_week", "duration_weeks", "peak_week"]
    print(table[[c for c in cols if c in table]].to_string(index=False))
    plot(panels)


def plot(panels):
    fig, axes = plt.subplots(5, 4, figsize=(20, 19))
    for ax, (title, df, ep) in zip(axes.flat, panels):
        x = np.arange(len(df)) - 26  # 0 = ISO week 1 of the season's year
        ax.fill_between(x, df["q1"], df["q3"], color="0.85", label="Q1–Q3 (channel)")
        ax.plot(x, df["med"], color="0.5", lw=1, label="median")
        ax.plot(x, df["cases"], color="k", lw=1.2, label="cases")
        ax.axvspan(-0.5, 51.5, color="tab:blue", alpha=0.07, label="calendar window")
        if ep is not None:
            ax.axvspan(x[ep[0]] - 0.5, x[ep[1]] + 0.5, color="tab:red", alpha=0.15, label="epidemic")
            ax.axvline(x[ep[0]], color="tab:red", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("weeks from ISO week 1 of the season's year", fontsize=8)
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    path = figure_path("endemic_channel", "calendar_years.png")
    fig.savefig(path, dpi=DPI)
    print(f"wrote {OUT}/channel.csv and {path}")


if __name__ == "__main__":
    main()
