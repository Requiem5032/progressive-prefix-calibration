"""Endemic-channel figure (Bortman zones) for the 20 hand-set epidemic windows of main.py.

Drawn as in the endemic corridors of epiCo (epiverse-trace) and epichannel (avallecam): the channel's
quartiles split the plane into four stacked zones -- success (0 to Q1), security (Q1 to the median),
alert (median to Q3) and epidemic (above Q3) -- and the observed weekly cases run over them. The
channel is the one of scripts/endemic_channel.py (Q1 / median / Q3 per ISO week of every earlier year
at the location, at least MIN_REF of them), applied causally: every week of ISO year Y is judged
against the channel of the years before Y, so the zones can step at a year boundary. Each panel
spans its window +- PAD weeks; the hand-set window (results/analysis/epidemic_windows/selection.csv) is
marked by solid lines, and the endemic-channel window it replaced (main.LOCATIONS_EPIDEMIC_WINDOWS_CHANNEL, the
one overlapping it at the same location, if any) is marked by dashed lines.

Writes results/figures/endemic_channel/zones.png (600 dpi, no figure titles).
With --full, draws instead each named location's whole record (monthly grid, its current windows) to
results/figures/endemic_channel/full_<ISO>[_<ADMIN1>].png, for choosing windows by eye.
With --records, draws instead the whole record of the five national and of the five regional
locations, each with its two windows, to results/figures/endemic_channel/records_{national,regional}.png.

    python -m scripts.plot_endemic_channel [--full ARG MYS NIC/MANAGUA | --records]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import LOCATIONS_EPIDEMIC_WINDOWS_CHANNEL
from scripts.endemic_channel import MIN_REF, channel
from scripts.endemic_channel_corpus import all_series
from scripts.extract_opendengue import load_weekly_data
from scripts.extract_opendengue_admin0 import load_weekly_admin0_data
from scripts.epiwindow_results import NAMES
from scripts.figure_io import DPI, figure_path

OUT = os.path.join("results", "analysis", "epidemic_windows")
SELECTION = os.path.join(OUT, "selection.csv")
CHANNEL_META = "data/opendengue/windows_epidemic_channel/metadata.csv"
PAD = 26  # weeks shown before and after each window
WIN = "#0072B2"  # epidemic windows: Okabe-Ito blue, with a white halo, stands out on every zone colour
HALO = [patheffects.withStroke(linewidth=3.5, foreground="white")]
# opaque; colour strength rises from success to epidemic (greyscale lightness 0.89 / 0.77 / 0.62 / 0.49),
# so the zones stay apart in black-and-white print
ZONES = [("Success", "#dcf0bc"), ("Security", "#f0c640"), ("Alert", "#e98a3c"), ("Epidemic", "#d45a48")]
COUNTRIES = {"BRA": "Brazil", "PER": "Peru", "NIC": "Nicaragua", "COL": "Colombia", "MEX": "Mexico"}


def place(iso, admin1):
    """Full place name for a panel title: 'Argentina', 'São Paulo, Brazil'."""
    name = NAMES.get((iso, admin1), iso if admin1 == "NATIONAL" else admin1.title())
    return name if admin1 == "NATIONAL" else f"{name}, {COUNTRIES.get(iso, iso)}"


def channel_frame(series):
    """Weekly frame (date, cases, q1, med, q3) over every year, channel NaN where < MIN_REF earlier years."""
    rows = []
    for y in range(min(series), max(series) + 1):
        ch, refs = channel(series, y)
        q = ch if len(refs) >= MIN_REF else np.full((3, 52), np.nan)
        cases = series.get(y, np.full(52, np.nan))
        for w in range(52):
            rows.append(dict(date=pd.Timestamp.fromisocalendar(y, w + 1, 1), cases=cases[w],
                             q1=q[0, w], med=q[1, w], q3=q[2, w]))
    return pd.DataFrame(rows).set_index("date")


def draw(ax, df, r, chan):
    x = df.index
    top = np.nanmax(df[["cases", "q3"]].to_numpy()) * 1.05
    edges = [np.zeros(len(df)), df["q1"], df["med"], df["q3"], np.full(len(df), top)]
    for (name, color), lo, hi in zip(ZONES, edges[:-1], edges[1:]):
        ax.fill_between(x, lo, hi, color=color, lw=0, label=f"{name} zone")
    ax.plot(x, df["cases"], color="k", lw=1.2, label="Observed cases")
    for d in (r.onset, r.end):
        ax.axvline(pd.Timestamp(d), color="tab:blue", lw=1.8)
    ax.plot([], [], color="tab:blue", lw=1.8, label="Hand-set window")
    if chan is not None:
        for d in chan:
            ax.axvline(pd.Timestamp(d), color="0.25", ls="--", lw=1)
        ax.plot([], [], color="0.25", ls="--", lw=1, label="Endemic-channel window")
    ax.set_ylim(0, top)
    ax.set_xlim(x[0], x[-1])
    ax.set_title(f"{place(r.iso, r.admin1)}: {r.onset} to {r.end}", fontsize=9)
    ax.set_ylabel("Weekly cases", fontsize=8)
    loc = mdates.AutoDateLocator(maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.tick_params(labelsize=7)


def plot_full(frames, sel, loc):
    """One location's whole record, its hand-set windows, a monthly grid."""
    iso, admin1 = loc
    df = frames[loc]
    df = df.loc[df["cases"].first_valid_index():df["cases"].last_valid_index()]
    wins = sel[(sel.iso == iso) & (sel.admin1 == admin1)]
    n_years = (df.index[-1] - df.index[0]).days / 365.25
    fig, ax = plt.subplots(figsize=(max(14, 2.2 * n_years), 5))
    top = np.nanmax(df[["cases", "q3"]].to_numpy()) * 1.05
    edges = [np.zeros(len(df)), df["q1"], df["med"], df["q3"], np.full(len(df), top)]
    for (name, color), lo, hi in zip(ZONES, edges[:-1], edges[1:]):
        ax.fill_between(df.index, lo, hi, color=color, lw=0, label=f"{name} zone")
    ax.plot(df.index, df["cases"], color="k", lw=1.1, label="Observed cases")
    for r in wins.itertuples():
        for d in (r.onset, r.end):
            ax.axvline(pd.Timestamp(d), color="tab:blue", lw=1.8)
        ax.text(pd.Timestamp(r.onset), top * 0.98, f" {r.onset} to {r.end}", fontsize=8, va="top",
                color="tab:blue")
    ax.plot([], [], color="tab:blue", lw=1.8, label="Current hand-set window")
    ax.set_ylim(0, top)
    ax.set_xlim(df.index[0], df.index[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.grid(which="major", axis="x", color="0.2", lw=0.8)
    ax.grid(which="minor", axis="x", color="0.5", lw=0.3)
    ax.set_ylabel("Weekly cases")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    path = figure_path("endemic_channel", f"full_{iso}" + ("" if admin1 == "NATIONAL" else
                                                         "_" + admin1.replace(" ", "_")) + ".png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path)


def plot_records(frames, sel, scale, path):
    """The whole record of every location at one scale, its two windows marked."""
    locs = list(dict.fromkeys((r.iso, r.admin1) for r in sel.itertuples() if r.scale == scale))
    fig, axes = plt.subplots(len(locs), 1, figsize=(6.3, 1.75 * len(locs)))
    for ax, loc in zip(axes, locs):
        df = frames[loc]
        df = df.loc[df["cases"].first_valid_index():df["cases"].last_valid_index()]
        top = np.nanmax(df[["cases", "q3"]].to_numpy()) * 1.12
        edges = [np.zeros(len(df)), df["q1"], df["med"], df["q3"], np.full(len(df), top)]
        for (name, color), lo, hi in zip(ZONES, edges[:-1], edges[1:]):
            ax.fill_between(df.index, lo, hi, color=color, lw=0, label=f"{name} zone")
        ax.plot(df.index, df["cases"], color="k", lw=0.7, label="Weekly cases", zorder=4)
        for r in sel[(sel.iso == loc[0]) & (sel.admin1 == loc[1])].itertuples():
            on, end = pd.Timestamp(r.onset), pd.Timestamp(r.end)
            for d in (on, end):
                ax.axvline(d, color=WIN, lw=1.6, path_effects=HALO, zorder=3)
            gap = pd.Timedelta(weeks=2)  # keeps the bars of back-to-back windows apart
            ax.plot([on + gap, end - gap], [top * 0.95] * 2, color=WIN, lw=4.5, solid_capstyle="butt",
                    path_effects=[patheffects.withStroke(linewidth=7, foreground="white")])
        ax.plot([], [], color=WIN, lw=4.5, label="Epidemic window")
        ax.set_ylim(0, top)
        ax.set_xlim(df.index[0], df.index[-1])
        ax.xaxis.set_major_locator(mdates.YearLocator(base=1 if len(df) < 52 * 12 else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        ax.tick_params(labelsize=6.5, length=2)
        ax.set_title(place(*loc), fontsize=8, pad=2)
        ax.set_ylabel("Weekly cases", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.6)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", nargs="+", metavar="ISO[/ADMIN1]",
                    help="only draw the whole record of these locations, e.g. --full ARG MYS NIC/MANAGUA")
    ap.add_argument("--records", action="store_true",
                    help="only draw the whole records of the national / regional locations")
    args = ap.parse_args()
    sel = pd.read_csv(SELECTION)
    meta = pd.read_csv(CHANNEL_META)
    assert len(meta) == len(LOCATIONS_EPIDEMIC_WINDOWS_CHANNEL)
    frames = {}
    for scale, loader, keys in (("admin1", load_weekly_data, ["ISO_A0", "adm_1_name"]),
                                ("admin0", load_weekly_admin0_data, ["ISO_A0"])):
        weekly = loader()
        if scale == "admin1":
            weekly = weekly.dropna(subset=["adm_1_name"])
        wanted = {(r.iso, r.admin1) for r in sel.itertuples() if r.scale == scale}
        for key, series in all_series(weekly, keys).items():
            k = (key[0], key[1] if scale == "admin1" else "NATIONAL")
            if k in wanted:
                frames[k] = channel_frame(series)

    if args.records:
        for scale, label in (("admin0", "national"), ("admin1", "regional")):
            path = figure_path("endemic_channel", f"records_{label}.png")
            plot_records(frames, sel, scale, path)
            print(path)
        return
    if args.full:
        for name in args.full:
            iso, _, admin1 = name.partition("/")
            plot_full(frames, sel, (iso, admin1 or "NATIONAL"))
        return
    fig, axes = plt.subplots(5, 4, figsize=(20, 17))
    for ax, r in zip(axes.flat, sel.itertuples()):
        on, end = pd.Timestamp(r.onset), pd.Timestamp(r.end)
        df = frames[(r.iso, r.admin1)]
        df = df.loc[on - pd.Timedelta(weeks=PAD):end + pd.Timedelta(weeks=PAD)]
        m = meta[(meta.iso == r.iso) & (meta.admin1 == r.admin1)]
        m = m[(pd.to_datetime(m.onset) <= end) & (pd.to_datetime(m.end) >= on)]
        draw(ax, df, r, (m.onset.iloc[0], m.end.iloc[0]) if len(m) else None)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat:  # collect the dashed-line entry from any panel that has it
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = figure_path("endemic_channel", "zones.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
