"""Build the variable-length epidemic windows that main.py calibrates on.

Reads the 20 windows chosen by scripts/select_epidemic_windows.py
(results/analysis/epidemic_windows/selection.csv: onset at the endemic channel's Q3 crossing, end where the
epidemic falls back below Q3) and writes data/opendengue/windows_epidemic/{metadata.csv,
trajectories.npz}, read by main.py:load_window.

  cases        raw weekly cases from onset to end (OpenDengue weekly rows as in
               scripts/endemic_channel_corpus.all_series), no missing week by selection
  norm_inc     causal running-mean normalization (prior_count 4), prior = median weekly mean of
               the location's years before the onset year (build_trough_windows.normalize)
  weather      weekly temperature / rain from data/opendengue/weather_full_history/<loc>/daily.csv
               (scripts/fetch_meteorology_history.py), aggregated by slice_window_weekly
  climatology  temperature_clim / rain_clim: for each window week, the mean of the same
               ISO week over the CLIM_YEARS ISO years before the onset's ISO year (week 53: the years
               that have one, else week 52). main.py drives the weeks after a prefix with it, so a
               prefix's fit and extrapolation never see weather after its last observed week.

Arrays have each window's own length (object arrays in the .npz).

    python -m scripts.build_epidemic_windows
"""
import os

import numpy as np
import pandas as pd

from scripts.build_trough_windows import normalize
from scripts.endemic_channel_corpus import all_series
from scripts.extract_opendengue import load_weekly_data
from scripts.extract_opendengue_admin0 import load_weekly_admin0_data
from scripts.extract_opendengue_weather import slice_window_weekly
from scripts.select_epidemic_windows import weekly_vector

SELECTION = "results/analysis/epidemic_windows/selection.csv"
HIST = "data/opendengue/weather_full_history"
OUT = "data/opendengue/windows_epidemic"
CLIM_YEARS = 30  # user: a 30-year same-ISO-week climatology


def load_daily(iso, admin1):
    folder = iso if admin1 == "NATIONAL" else f"{iso}_{admin1.replace(' ', '_')}"
    return pd.read_csv(os.path.join(HIST, folder, "daily.csv"), parse_dates=["date"])


def weekly_weather(daily, iso, admin1, start, n_weeks):
    wk = slice_window_weekly(daily, start, n_weeks)
    temp, rain = wk["temperature_2m_mean"].to_numpy(), wk["rain_mean"].to_numpy()
    if np.isnan(temp).any() or np.isnan(rain).any():
        raise ValueError(f"{iso}/{admin1}: missing weather in the window from {start.date()}")
    return temp, rain


def weekly_climatology(daily, onset, n_weeks, years=CLIM_YEARS):
    """Per window week: mean weekly temperature / rain of the same ISO week over the `years` ISO years
    before the onset's ISO year. Weekly values are Monday-Sunday means of the daily series, as in
    slice_window_weekly (rain: mean mm/day)."""
    d = daily.dropna(subset=["temperature_2m_mean", "rain_sum"])
    iso = d["date"].dt.isocalendar()
    wk = d.groupby([iso["year"], iso["week"]])[["temperature_2m_mean", "rain_sum"]].mean()
    y0 = onset.isocalendar()[0]
    base = wk[(wk.index.get_level_values(0) >= y0 - years) & (wk.index.get_level_values(0) < y0)]
    if base.index.get_level_values(0).nunique() != years:
        raise ValueError(f"climatology from {onset.date()}: {base.index.get_level_values(0).nunique()} of {years} years")
    by_week = base.groupby(level=1).mean()
    temp, rain = [], []
    for k in range(n_weeks):
        w = (onset + pd.Timedelta(days=7 * k)).isocalendar()[1]
        if w not in by_week.index:  # week 53 absent from every base year
            w = 52
        temp.append(by_week.loc[w, "temperature_2m_mean"]); rain.append(by_week.loc[w, "rain_sum"])
    return np.array(temp), np.array(rain)


def main():
    sel = pd.read_csv(SELECTION)
    series = {}
    for scale, loader, keys in (("admin1", load_weekly_data, ["ISO_A0", "adm_1_name"]),
                                ("admin0", load_weekly_admin0_data, ["ISO_A0"])):
        weekly = loader()
        if scale == "admin1":
            weekly = weekly.dropna(subset=["adm_1_name"])
        wanted = {(r.iso, r.admin1) for r in sel.itertuples() if r.scale == scale}
        for key, s in all_series(weekly, keys).items():
            loc = (key[0], key[1] if scale == "admin1" else "NATIONAL")
            if loc in wanted:
                series[loc] = s

    rows, arrays = [], {k: [] for k in ("cases", "norm_inc", "prior_means", "temperature_2m_mean", "rain_mean",
                                        "temperature_clim", "rain_clim")}
    for r in sel.itertuples():
        s = series[(r.iso, r.admin1)]
        onset, end = pd.Timestamp(r.onset), pd.Timestamp(r.end)
        cases = weekly_vector(s).loc[onset:end].to_numpy(dtype=np.float64)
        assert len(cases) == r.window_weeks and not np.isnan(cases).any(), (r.iso, r.admin1, r.onset)
        norm, prior = normalize(cases, s, onset.isocalendar()[0])
        daily = load_daily(r.iso, r.admin1)
        temp, rain = weekly_weather(daily, r.iso, r.admin1, onset, len(cases))
        temp_clim, rain_clim = weekly_climatology(daily, onset, len(cases))
        rows.append(dict(iso=r.iso, admin1=r.admin1, scale=r.scale, window=str(onset.date()),
                         onset=str(onset.date()), end=str(end.date()), n_weeks=len(cases),
                         onset_iso_year=int(r.onset_iso_year), onset_iso_week=int(r.onset_iso_week),
                         peak_week=int(np.argmax(cases)) + 1, total_cases=float(cases.sum()), prior_val=prior))
        for k, v in (("cases", cases), ("norm_inc", norm), ("prior_means", prior),
                     ("temperature_2m_mean", temp), ("rain_mean", rain),
                     ("temperature_clim", temp_clim), ("rain_clim", rain_clim)):
            arrays[k].append(v)

    os.makedirs(OUT, exist_ok=True)
    meta = pd.DataFrame(rows)
    meta.to_csv(os.path.join(OUT, "metadata.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "trajectories.npz"),
                        **{k: (np.array(v, dtype=np.float64) if k == "prior_means" else np.array(v, dtype=object))
                           for k, v in arrays.items()})
    print(meta[["iso", "admin1", "window", "end", "n_weeks", "peak_week", "total_cases", "prior_val"]].to_string(index=False))
    print(f"wrote {OUT}/metadata.csv and trajectories.npz")


if __name__ == "__main__":
    main()
