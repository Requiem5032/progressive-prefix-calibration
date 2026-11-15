"""Pick 10 locations x 2 epidemics with epidemic-aligned 52-week windows (selection only, no fits).

An epidemic is an endemic-channel episode (scripts/endemic_channel_corpus.py: quartiles of every
earlier year, at least 5; 2 consecutive weeks above Q3). With ONSET_RULE = "q3" its window starts
at that Q3 crossing. ONSET_RULE = "median" starts it at the beginning of the run of weeks above the
channel's median that leads into the crossing (the run ends, going back, at 2 consecutive weeks at
or below the median); in growing series that run reaches the start of the record, which leaves too
few eligible locations.
With WINDOW = "episode", as Lizarralde-Bejarano 2017 dated Bello 2010, the window ends at the epidemic's own end (2 consecutive weeks back at or below Q3), so its length
varies and it holds one epidemic. WINDOW = "fixed" runs N = 52 weeks from the start instead.
With SPLIT_FRAC set, an episode is cut into separate epidemics at every
trough that falls below SPLIT_FRAC of both the peak before it and the peak after it (3-week centred
mean): out of season Q3 can be a few cases a week, so two epidemics with an almost empty gap between
them (ARG 2023-24, SAO PAULO 2019-20) stay above Q3 and form one episode. The earlier epidemic ends
the week before the trough and the later one starts at the trough. A run of high transmission with
shallow troughs (MYS 2018-20, VALLE 2015-16) stays one window. SPLIT_FRAC = None turns this off.
MANUAL_WINDOWS: the endemic channel picks the locations; the onset and end of each window are then
set by eye from the case curves, from the low point before the rise to the return to baseline,
snapped to ISO-week Mondays. None = use the channel's windows.
Episode windows are limited to at most MAX_WEEKS weeks (longer runs above
Q3 are several epidemics merged by a rising trend), at least MIN_CASES cases (the corpus minimum),
and a peak no earlier than window week MIN_PEAK_WEEK (the early 4-week prefix ends before the peak).

A window is eligible when
  - its epidemic's onset is not censored (with ONSET_RULE "median": nor its median run), so the
    channel saw the weeks before it,
  - every week of the window is reported (no missing week); with WINDOW "episode", the epidemic's
    end is observed (not cut off by a data gap or the end of the record),
  - the epidemic lasts at least MIN_EPI_WEEKS (a short spike is not an epidemic),
  - the epidemic's own peak is the highest week of the window (the window is about this epidemic),
  - the location is geocoded for weather (data/opendengue/admin{0,1}_geocoding.csv, flag OK),
  - the country is in Southeast Asia or Latin America (SEA, LATAM below).
Burden = total cases in the window. Each location keeps its two highest-burden eligible windows that
do not overlap; a location needs two. Selection rule:
  admin0: the 2 highest-burden Latin American and the 3 highest-burden Southeast Asian countries,
          leaving out REGIONAL_ONLY;
  admin1: per remaining country (no overlap with the admin0 set), its highest-burden region, then
          the 5 highest-burden countries.
REGIONAL_ONLY = {COL, BRA}: two-window admin1 locations exist in five countries only, so Colombia and Brazil contribute a region each and the national Latin American
pair is taken from the rest.
A location's burden is the sum of its two windows.

Writes results/analysis/epidemic_windows/{candidates.csv, selection.csv} and
results/figures/epidemic_windows/selection.png.

    python -m scripts.select_epidemic_windows
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.endemic_channel_corpus import all_series, evaluate
from scripts.extract_opendengue import load_weekly_data
from scripts.extract_opendengue_admin0 import load_weekly_admin0_data
from scripts.figure_io import DPI, figure_path

DATA = "data/opendengue"
EPISODES = "results/analysis/endemic_channel_corpus/episodes.csv"
OUT = os.path.join("results", "analysis", "epidemic_windows")
N = 52
MIN_EPI_WEEKS = 8
PERSIST = 2
REGIONAL_ONLY = {"COL", "BRA"}
ONSET_RULE = "q3"  # or "median" (see the module docstring)
WINDOW = "episode"  # or "fixed" (52 weeks)
MAX_WEEKS, MIN_CASES, MIN_PEAK_WEEK = 78, 100, 5  # episode-window limits
# (scale, iso, admin1, onset, end), hand-set from the user's marks on selection.png
MANUAL_WINDOWS = [
    ("admin0", "ARG", "NATIONAL", "2023-08-21", "2024-06-10"),
    ("admin0", "ARG", "NATIONAL", "2023-01-16", "2023-08-14"),
    ("admin0", "HND", "NATIONAL", "2024-01-29", "2024-12-23"),  # a week after the one-week dip of 2024-01-22
    ("admin0", "HND", "NATIONAL", "2019-02-04", "2020-04-06"),
    ("admin0", "MYS", "NATIONAL", "2019-10-21", "2020-04-13"),
    ("admin0", "MYS", "NATIONAL", "2016-11-14", "2017-10-16"),
    ("admin0", "LAO", "NATIONAL", "2018-12-17", "2019-12-30"),
    ("admin0", "LAO", "NATIONAL", "2017-04-17", "2017-11-20"),  # channel window; LAO 2024 has 7 missing weeks before it
    ("admin0", "SGP", "NATIONAL", "2020-03-16", "2021-01-18"),
    ("admin0", "SGP", "NATIONAL", "2015-10-19", "2016-05-30"),
    ("admin1", "BRA", "SAO PAULO", "2023-08-28", "2024-10-21"),
    ("admin1", "BRA", "SAO PAULO", "2018-11-26", "2019-08-26"),
    ("admin1", "PER", "PIURA", "2022-11-28", "2023-12-25"),
    ("admin1", "PER", "PIURA", "2017-02-20", "2017-08-28"),
    ("admin1", "NIC", "MANAGUA", "2019-02-04", "2020-06-01"),
    ("admin1", "NIC", "MANAGUA", "2022-04-11", "2022-11-07"),  # last reported week (data end)
    ("admin1", "COL", "VALLE", "2019-07-08", "2020-09-28"),
    ("admin1", "COL", "VALLE", "2015-09-07", "2016-10-10"),
    ("admin1", "MEX", "SAN LUIS POTOSI", "2019-02-25", "2020-03-23"),  # ends the week before the 2020-03-30 low point
    ("admin1", "MEX", "SAN LUIS POTOSI", "2020-03-30", "2021-02-08"),  # starts at the low point (20 cases)
]
SPLIT_FRAC = 0.1  # cut an episode at a trough below this share of the peaks on both sides (None = off)
SEA = {"BRN", "KHM", "IDN", "LAO", "MYS", "MMR", "PHL", "SGP", "THA", "TLS", "VNM"}
LATAM = {"ARG", "BOL", "BRA", "CHL", "COL", "CRI", "CUB", "DOM", "ECU", "SLV", "GTM", "HTI", "HND", "MEX",
         "NIC", "PAN", "PRY", "PER", "PRI", "URY", "VEN", "GUF", "GLP", "MTQ", "BLM", "MAF"}


def weekly_vector(series):
    """Continuous (monday, cases) over a location's years, NaN where not reported."""
    years = sorted(series)
    dates, cases = [], []
    for y in range(years[0], years[-1] + 1):
        c = series.get(y, np.full(N, np.nan))
        dates += [pd.Timestamp.fromisocalendar(y, w, 1) for w in range(1, N + 1)]
        cases += list(c)
    return pd.Series(cases, index=pd.DatetimeIndex(dates))


def median_onsets(series):
    """{Q3-onset Monday: median-run onset Monday or None (censored)} for one location."""
    df = evaluate(series)
    if df is None:
        return {}
    df = df[df["week"] > 0].reset_index(drop=True) if (df["week"] == 0).any() else df
    cases, med = df["cases"].to_numpy(), df["med"].to_numpy()
    below = ~(cases > med)  # NaN counts as below
    out = {}
    for s in range(len(df)):
        if not (cases[s] > df["q3"].iat[s]):
            continue
        i = s
        while i >= PERSIST and not below[i - PERSIST:i].all():
            i -= 1
        censored = i < PERSIST or np.isnan(cases[max(i - PERSIST, 0):i]).any()
        while i < s and below[i]:
            i += 1
        out[pd.Timestamp.fromisocalendar(int(df["year"].iat[s]), int(df["week"].iat[s]), 1)] = (
            None if censored else pd.Timestamp.fromisocalendar(int(df["year"].iat[i]), int(df["week"].iat[i]), 1))
    return out


def split_points(cases, frac):
    """Indices where an episode is cut: troughs of the 3-week centred mean below `frac` of the
    highest week before them (since the last cut) and of a later week."""
    x = pd.Series(cases).rolling(3, center=True, min_periods=1).mean().to_numpy()
    cuts, peak, trough, ti = [], x[0], x[0], 0
    for i in range(1, len(x)):
        if x[i] < trough:
            trough, ti = x[i], i
        if trough < frac * peak and trough < frac * x[i]:
            cuts.append(ti)
            peak = trough = x[i]
            ti = i
        elif x[i] > peak:
            peak = trough = x[i]
            ti = i
    return cuts


def segments(win):
    """An episode window cut at its split points (one piece when SPLIT_FRAC is None)."""
    if WINDOW != "episode" or SPLIT_FRAC is None or win.isna().any():
        return [win]
    bounds = [0] + split_points(win.to_numpy(), SPLIT_FRAC) + [len(win)]
    return [win.iloc[a:b] for a, b in zip(bounds[:-1], bounds[1:])]


def candidates(ep, vectors, geocoded, onsets):
    rows = []
    for r in ep.itertuples():
        key = (r.scale, r.iso, r.admin1)
        if r.onset_censored or r.duration_weeks < MIN_EPI_WEEKS or key not in vectors or (r.iso, r.admin1) not in geocoded:
            continue
        region = "SEA" if r.iso in SEA else "LATAM" if r.iso in LATAM else None
        if region is None:
            continue
        v = vectors[key]
        q3_onset = pd.Timestamp(r.onset)
        onset = q3_onset if ONSET_RULE == "q3" else onsets[key].get(q3_onset)
        if onset is None or onset not in v.index:
            continue
        i = v.index.get_loc(onset)
        if WINDOW == "episode":
            if r.end_censored:
                continue
            win = v.loc[onset:pd.Timestamp(r.end)]
        else:
            win = v.iloc[i:i + N]
            if len(win) < N:
                continue
        if win.isna().any():
            continue
        pieces = segments(win)
        for k, seg in enumerate(pieces):
            # an unsplit window must peak at its episode's peak; a split piece is its own epidemic
            peak = pd.Timestamp(r.peak) if len(pieces) == 1 else seg.idxmax()
            if seg.idxmax() != peak:
                continue
            if WINDOW == "episode" and (len(seg) > MAX_WEEKS or seg.sum() < MIN_CASES or len(seg) < MIN_EPI_WEEKS
                                        or int(seg.values.argmax()) + 1 < MIN_PEAK_WEEK):
                continue
            start = seg.index[0]
            rows.append(dict(scale=r.scale, region=region, iso=r.iso, admin1=r.admin1,
                             onset=start.date(), onset_iso_year=start.isocalendar()[0],
                             onset_iso_week=start.isocalendar()[1], q3_onset=q3_onset.date(),
                             weeks_before_q3=(q3_onset - start).days // 7,
                             end=(seg.index[-1]).date(), window_weeks=len(seg), peak=peak.date(),
                             peak_week_in_window=int(seg.values.argmax()) + 1,
                             window_cases=float(seg.sum()), epidemic_weeks=int(r.duration_weeks),
                             piece=k + 1, n_pieces=len(pieces)))
    return pd.DataFrame(rows)


def two_windows(loc):
    """The two highest-burden windows of one location that do not overlap (or None)."""
    loc = loc.sort_values("window_cases", ascending=False)
    first = loc.iloc[0]
    f0, f1 = pd.Timestamp(first["onset"]), pd.Timestamp(first["end"])
    for _, r in loc.iloc[1:].iterrows():
        r0, r1 = pd.Timestamp(r["onset"]), pd.Timestamp(r["end"])
        if r1 < f0 or r0 > f1:
            return pd.DataFrame([first, r])
    return None


def main():
    geocoded = set()
    for f in ("admin0_geocoding.csv", "admin1_geocoding.csv"):
        g = pd.read_csv(os.path.join(DATA, f))
        geocoded |= {(r.iso, r.admin1) for r in g.itertuples() if r.flag == "OK"}
    ep = pd.read_csv(EPISODES)
    vectors, onsets = {}, {}
    for scale, loader, keys in (("admin1", load_weekly_data, ["ISO_A0", "adm_1_name"]),
                                ("admin0", load_weekly_admin0_data, ["ISO_A0"])):
        weekly = loader()
        if scale == "admin1":
            weekly = weekly.dropna(subset=["adm_1_name"])
        for key, series in all_series(weekly, keys).items():
            k = (scale, key[0], key[1] if scale == "admin1" else "NATIONAL")
            vectors[k] = weekly_vector(series)
            onsets[k] = median_onsets(series)

    cand = candidates(ep, vectors, geocoded, onsets)
    os.makedirs(OUT, exist_ok=True)
    cand.to_csv(os.path.join(OUT, "candidates.csv"), index=False)

    pairs = []
    for (scale, iso, admin1), loc in cand.groupby(["scale", "iso", "admin1"]):
        two = two_windows(loc)
        if two is not None:
            pairs.append((scale, iso, admin1, loc["region"].iloc[0], float(two["window_cases"].sum()), two))
    locs = pd.DataFrame([p[:5] for p in pairs], columns=["scale", "iso", "admin1", "region", "burden"])
    by_key = {p[:3]: p[5] for p in pairs}

    a0 = locs[locs["scale"] == "admin0"].sort_values("burden", ascending=False)
    a0 = a0[~a0["iso"].isin(REGIONAL_ONLY)]
    national = pd.concat([a0[a0["region"] == "LATAM"].head(2), a0[a0["region"] == "SEA"].head(3)])
    a1 = locs[(locs["scale"] == "admin1") & ~locs["iso"].isin(national["iso"])]
    a1 = a1.sort_values("burden", ascending=False).drop_duplicates("iso").head(5)
    chosen = pd.concat([national, a1])

    sel = pd.concat([by_key[(r.scale, r.iso, r.admin1)].assign(location_burden=r.burden)
                     for r in chosen.itertuples()], ignore_index=True)
    if MANUAL_WINDOWS:
        sel = manual_selection(vectors, sel)
    sel.to_csv(os.path.join(OUT, "selection.csv"), index=False)
    print("eligible windows:", len(cand), "| locations with two eligible windows:", len(locs),
          f"(admin0 SEA {sum((locs.scale == 'admin0') & (locs.region == 'SEA'))}, "
          f"admin0 LATAM {sum((locs.scale == 'admin0') & (locs.region == 'LATAM'))}, "
          f"admin1 {sum(locs.scale == 'admin1')} in {locs[locs.scale == 'admin1'].iso.nunique()} countries)")
    print(sel[["scale", "iso", "admin1", "onset", "end", "window_weeks", "peak_week_in_window",
               "window_cases"]].to_string(index=False))
    print("window length: min", sel.window_weeks.min(), "median", sel.window_weeks.median(), "max", sel.window_weeks.max(),
          "| windows peaking in week <= 4:", int((sel.peak_week_in_window <= 4).sum()))
    print("\nruners-up (admin0):")
    print(a0[~a0["iso"].isin(national["iso"])].head(6).to_string(index=False))
    print("runners-up (admin1, best region per country):")
    rest = locs[(locs["scale"] == "admin1") & ~locs["iso"].isin(national["iso"])].sort_values("burden", ascending=False)
    print(rest.drop_duplicates("iso").iloc[5:].to_string(index=False))
    plot(sel, vectors)


def manual_selection(vectors, auto):
    """selection.csv rows for MANUAL_WINDOWS; checks every window is fully reported."""
    burden = auto.groupby(["iso", "admin1"])["location_burden"].first()
    rows = []
    for scale, iso, admin1, onset, end in MANUAL_WINDOWS:
        v = vectors[(scale, iso, admin1)]
        start, stop = pd.Timestamp(onset), pd.Timestamp(end)
        win = v.loc[start:stop]
        if start not in v.index or stop not in v.index or win.isna().any():
            raise ValueError(f"{iso}/{admin1} {onset}..{end}: not ISO-week Mondays or missing weeks")
        rows.append(dict(scale=scale, region="SEA" if iso in SEA else "LATAM", iso=iso, admin1=admin1,
                         onset=start.date(), onset_iso_year=start.isocalendar()[0],
                         onset_iso_week=start.isocalendar()[1], q3_onset=None, weeks_before_q3=None,
                         end=stop.date(), window_weeks=len(win), peak=win.idxmax().date(),
                         peak_week_in_window=int(win.values.argmax()) + 1, window_cases=float(win.sum()),
                         epidemic_weeks=None, piece=None, n_pieces=None,
                         location_burden=burden.get((iso, admin1)), manual=True))
    return pd.DataFrame(rows)


def plot(sel, vectors):
    fig, axes = plt.subplots(5, 4, figsize=(20, 17))
    for ax, r in zip(axes.flat, sel.itertuples()):
        v = vectors[(r.scale, r.iso, r.admin1)]
        start = pd.Timestamp(r.onset)
        span = v[(v.index >= start - pd.Timedelta(weeks=26)) & (v.index <= pd.Timestamp(r.end) + pd.Timedelta(weeks=26))]
        ax.plot(span.index, span.values, color="k", lw=1)
        ax.axvspan(start, pd.Timestamp(r.end), color="tab:green", alpha=0.12, label="window")
        cal = pd.Timestamp.fromisocalendar(start.isocalendar()[0], 1, 1)
        ax.axvline(cal, color="tab:blue", ls=":", lw=1, label="ISO week 1")
        ax.set_title(f"{r.iso} {'' if r.admin1 == 'NATIONAL' else r.admin1.title()} — onset {r.onset} "
                     f"(wk {r.onset_iso_week}) → {r.end}", fontsize=9)
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    path = figure_path("epidemic_windows", "selection.png")
    fig.savefig(path, dpi=DPI)
    print(f"wrote {OUT}/candidates.csv, selection.csv and {path}")


if __name__ == "__main__":
    main()
