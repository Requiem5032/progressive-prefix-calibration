"""Endemic channel for every OpenDengue location with weekly data (admin0 and admin1).

Same channel and epidemic rule as scripts/endemic_channel.py (quartiles of every earlier year
per ISO week, at least MIN_REF of them; an epidemic starts at PERSIST consecutive weeks above Q3
and ends at PERSIST weeks back at or below Q3), run causally over each location's whole weekly history: every week of
ISO year Y is judged against the channel built from the years before Y. Years with fewer than
MIN_REF reference years are not evaluated. Missing years are kept as NaN weeks, which end an
episode (NaN counts as not above Q3), so episodes next to a gap are flagged as censored.

Locations are built as in extract_opendengue / extract_opendengue_admin0 (admin1: every row of an
adm_1_name summed per date, admin2 rows included; admin0: S_res == 'Admin0'), Sunday dates shifted
to Monday, week 53 merged into week 52.

Writes results/analysis/endemic_channel_corpus/
  episodes.csv        one row per epidemic: onset, end, peak, duration, cases, censoring flags
  location_years.csv  one row per evaluated location-year: epidemic in the year, onset week,
                      whether ISO week 1 lies inside an epidemic that began in an earlier year
                      (week1_mid_epidemic), and whether the year is in the calendar-year corpus
                      (data/opendengue/metadata{,_admin0}.csv: calendar windows with >= 100 cases)
  summary.txt         corpus-level counts
  results/figures/endemic_channel/corpus.png  onset and peak weeks, and the mid-epidemic share of calendar windows

    python -m scripts.endemic_channel_corpus
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.endemic_channel import MIN_REF, MIN_WEEKS, channel, episodes
from scripts.extract_opendengue import load_weekly_data
from scripts.extract_opendengue_admin0 import load_weekly_admin0_data
from scripts.figure_io import DPI, figure_path

OUT = os.path.join("results", "analysis", "endemic_channel_corpus")
DATA = "data/opendengue"


def all_series(weekly, keys):
    """{location key: {iso_year: 52 raw weekly cases}} for every location in `weekly`."""
    g = weekly.groupby(keys + ["date"], as_index=False)["dengue_total"].sum()
    cal = g["date"].dt.isocalendar()
    g["year"], g["week"] = cal["year"].astype(int).values, cal["week"].astype(int).values
    out = {}
    for loc, lg in g.groupby(keys):
        series = {}
        for year, yg in lg.groupby("year"):
            cases = np.full(53, np.nan)
            cases[yg["week"].values - 1] = yg["dengue_total"].values
            if not np.isnan(cases[52]):
                cases[51] = np.nansum([cases[51], cases[52]])
            series[int(year)] = cases[:52]
        out[loc if isinstance(loc, tuple) else (loc,)] = series
    return out


def evaluate(series):
    """Weekly frame (year, week, cases, med, q3) over every evaluable year, missing years as NaN."""
    years = sorted(series)
    frames = []
    for y in range(years[0], years[-1] + 1):
        ch, refs = channel(series, y)
        if len(refs) < MIN_REF:
            continue
        cases = series.get(y, np.full(52, np.nan))
        frames.append(pd.DataFrame(dict(year=y, week=np.arange(1, 53), cases=cases, med=ch[1], q3=ch[2],
                                        n_ref=len(refs))))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    # a skipped (non-evaluable) year inside the range breaks continuity: insert a NaN row there
    jump = np.r_[False, np.diff(df["year"].values) > 1]
    if jump.any():
        gaps = df[jump].assign(cases=np.nan, med=np.nan, q3=np.nan, week=0)
        df = pd.concat([df, gaps]).sort_values(["year", "week"], kind="stable").reset_index(drop=True)
    return df


def monday(year, week):
    return pd.Timestamp.fromisocalendar(int(year), int(week), 1).date()


def run_location(scale, iso, admin1, series, corpus):
    df = evaluate(series)
    if df is None:
        return [], []
    cases = df["cases"].to_numpy()
    eps = episodes(df)
    ep_rows, ep_of = [], np.full(len(df), -1)
    for k, (s, e) in enumerate(eps):
        ep_of[s:e + 1] = k
        seg = df.iloc[s:e + 1]
        p = int(seg["cases"].idxmax())
        ep_rows.append(dict(
            scale=scale, iso=iso, admin1=admin1,
            onset=monday(df.at[s, "year"], df.at[s, "week"]), onset_year=int(df.at[s, "year"]),
            onset_week=int(df.at[s, "week"]),
            end=monday(df.at[e, "year"], df.at[e, "week"]), duration_weeks=e - s + 1,
            peak=monday(df.at[p, "year"], df.at[p, "week"]), peak_year=int(df.at[p, "year"]),
            peak_week=int(df.at[p, "week"]), peak_cases=float(df.at[p, "cases"]),
            total_cases=float(np.nansum(seg["cases"])),
            onset_censored=bool(s == 0 or np.isnan(cases[s - 1])),
            end_censored=bool(e == len(df) - 1 or np.isnan(cases[e + 1]))))
    ly_rows = []
    for y, yg in df[df["week"] > 0].groupby("year"):
        if np.sum(~np.isnan(yg["cases"].values)) < MIN_WEEKS:
            continue
        idx = yg.index.values
        in_year = sorted(set(ep_of[idx]) - {-1})
        w1 = ep_of[idx[0]]
        onsets = [ep_rows[k] for k in in_year if ep_rows[k]["onset_year"] == y]
        # the year before must have been evaluated (no gap, not the first evaluated year) to judge week 1
        known_before = bool(idx[0] > 0 and not np.isnan(cases[idx[0] - 1]))
        pk = int(yg["cases"].idxmax()) if yg["cases"].notna().any() else None
        pe = ep_of[pk] if pk is not None else -1
        main_ep = ep_rows[pe] if pe >= 0 else None
        main_earlier = (np.nan if main_ep is None or main_ep["onset_censored"]
                        else bool(eps[pe][0] < idx[0]))
        ly_rows.append(dict(
            scale=scale, iso=iso, admin1=admin1, year=int(y), n_ref=int(yg["n_ref"].iloc[0]),
            epidemic_in_year=bool(in_year), n_onsets=len(onsets),
            first_onset_week=onsets[0]["onset_week"] if onsets else np.nan,
            week1_mid_epidemic=(bool(w1 >= 0 and eps[w1][0] < idx[0]) if known_before else np.nan),
            peak_in_epidemic=main_ep is not None,
            main_onset_year=main_ep["onset_year"] if main_ep else np.nan,
            main_onset_week=main_ep["onset_week"] if main_ep else np.nan,
            # the epidemic holding the year's peak began before ISO week 1 (NaN: no such epidemic, or onset censored)
            main_epidemic_began_earlier=main_earlier,
            in_calendar_corpus=(iso, admin1, int(y)) in corpus))
    return ep_rows, ly_rows


def frac(df, col):
    v = df[col].dropna().astype(bool)
    return f"{v.mean():.0%} = {int(v.sum())} of {len(v)} known"


def main():
    corpus = set()
    for f in ("metadata.csv", "metadata_admin0.csv"):
        m = pd.read_csv(os.path.join(DATA, f))
        corpus |= {(r.iso, r.admin1, int(r.iso_year)) for r in m.itertuples()}

    eps, lys = [], []
    a1 = all_series(load_weekly_data().dropna(subset=["adm_1_name"]), ["ISO_A0", "adm_1_name"])
    a0 = all_series(load_weekly_admin0_data(), ["ISO_A0"])
    for scale, locs in (("admin1", a1), ("admin0", a0)):
        for key, series in locs.items():
            iso, admin1 = key[0], (key[1] if scale == "admin1" else "NATIONAL")
            e, ly = run_location(scale, iso, admin1, series, corpus)
            eps += e
            lys += ly

    os.makedirs(OUT, exist_ok=True)
    ep, ly = pd.DataFrame(eps), pd.DataFrame(lys)
    ep.to_csv(os.path.join(OUT, "episodes.csv"), index=False)
    ly.to_csv(os.path.join(OUT, "location_years.csv"), index=False)

    lines = []
    for scale in ("admin0", "admin1"):
        s = ly[ly["scale"] == scale]
        c = s[s["in_calendar_corpus"]]
        se = ep[ep["scale"] == scale]
        lines += [
            f"[{scale}] locations evaluated: {s[['iso', 'admin1']].drop_duplicates().shape[0]}, "
            f"location-years evaluated: {len(s)} (calendar-year corpus: {len(c)})",
            f"  epidemics found: {len(se)} (onset censored {int(se['onset_censored'].sum())}, "
            f"end censored {int(se['end_censored'].sum())}); median duration {se['duration_weeks'].median():.0f} weeks",
            f"  location-years with an epidemic: {s['epidemic_in_year'].mean():.0%} (corpus {c['epidemic_in_year'].mean():.0%})",
            f"  main epidemic (the one holding the year's peak) began in an earlier year: "
            f"{frac(s, 'main_epidemic_began_earlier')} (corpus {frac(c, 'main_epidemic_began_earlier')})",
            f"  week 1 inside any epidemic begun earlier, short ones included: "
            f"{frac(s, 'week1_mid_epidemic')} (corpus {frac(c, 'week1_mid_epidemic')})",
        ]
    text = "\n".join(lines)
    open(os.path.join(OUT, "summary.txt"), "w").write(text + "\n")
    print(text)
    plot(ep, ly)


def plot(ep, ly):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bins = np.arange(0.5, 53.5, 1)
    for scale, color in (("admin1", "tab:blue"), ("admin0", "tab:orange")):
        e = ep[(ep["scale"] == scale) & ~ep["onset_censored"]]
        axes[0].hist(e["onset_week"], bins=bins, alpha=0.6, color=color, label=f"{scale} (n={len(e)})")
        axes[1].hist(e["peak_week"], bins=bins, alpha=0.6, color=color, label=f"{scale} (n={len(e)})")
    for ax, t in zip(axes[:2], ("ISO week of epidemic onset", "ISO week of epidemic peak")):
        ax.set_xlabel(t)
        ax.set_ylabel("epidemics")
        ax.legend()
    c = (ly[ly["in_calendar_corpus"]].dropna(subset=["main_epidemic_began_earlier"])
         .assign(v=lambda d: d["main_epidemic_began_earlier"].astype(float)).groupby("iso")["v"].agg(["mean", "size"]))
    c = c[c["size"] >= 3].sort_values("mean")
    axes[2].barh(c.index, c["mean"], color="tab:red")
    for i, (m, n) in enumerate(zip(c["mean"], c["size"])):
        axes[2].text(m + 0.01, i, f"n={n}", va="center", fontsize=7)
    axes[2].set_xlim(0, 1.1)
    axes[2].set_xlabel("share of corpus calendar windows whose main epidemic began the year before")
    axes[2].tick_params(axis="y", labelsize=7)
    axes[2].set_title("per country (>= 3 corpus location-years)")
    fig.tight_layout()
    path = figure_path("endemic_channel", "corpus.png")
    fig.savefig(path, dpi=DPI)
    print(f"wrote {OUT}/episodes.csv, location_years.csv, summary.txt and {path}")


if __name__ == "__main__":
    main()
