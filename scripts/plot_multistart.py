"""Figures for the multistart sweeps, from results/fits/transform-the-response/multistart/{plain,climate}/*/results.json.

Reads only the converted results.json files (scripts/multistart_to_results.py) and the raw
sweep files -- no fit is rerun. Style, palette and output paths come from scripts.figstyle;
figures go to results/figures/multistart/.

Only the two diagnostics that have no analogue among the other figures live here. Everything
that compares methods -- fit overlays, error distribution, climate vs plain, error vs cost --
is drawn by scripts/epiwindow_results.py --figures, so multistart
appears on the same axes, in the same units (weekly cases) and with the same observed bars as
the four networks. Do not re-draw those here: a second style for the same
comparison is not comparable.

Figures:
  identifiability   parameter spread inside the within-1 % retained set, plain and climate
  published_rates   each best full-window fit's rates against Lizarralde's published intervals

Run from the repository root:  python -m scripts.plot_multistart
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.figstyle import INK, MUTED, STYLE, TEXT_WIDTH, save, setup_fonts, tidy
from scripts.multistart_lhs import CLIMATE_FREE_RATES, LIZARRALDE_BOUNDS
from scripts.epiwindow_results import NAMES, ORDER, label as window_label

FRAC_TITLES = ["50 %", "67 %", "83 %", "100 %"]
PREFIX_COLORS = ["#c6dbef", "#6baed6", "#2a78d6", "#08306b"]
FREE_COLOR = "#2a78d6"   # ICs and scale parameters: no published interval, no band
MODELS = ["plain", "climate"]
SRC = "results/analysis/multistart/transform-the-response/pubrates_allwindows{}"


def load(model):
    out = {}
    for f in sorted(glob.glob(f"results/fits/transform-the-response/multistart/{model}/*/results.json")):
        j = json.load(open(f))
        out[(j["iso"], j["admin1"], j["year"])] = j
    return out


def order(keys):
    return sorted(keys, key=lambda k: (ORDER.index((k[0], k[1])), k[2]))


_TITLES = {}


def title(k):
    """'Argentina 2023' / 'Argentina 2023--24' -- the same window label as the other figures, so the two
    windows of a location that share an onset year stay distinguishable."""
    return _TITLES[k]


def identifiability(R):
    """Spread (max/min) of each parameter inside the within-1 % retained set, all windows."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, TEXT_WIDTH * 0.46))
    for ax, model in zip(axes, MODELS):
        src = SRC.format("_climate" if model == "climate" else "")
        agg = {}
        for f in glob.glob(f"{src}/*.json"):
            d = json.load(open(f))
            ok = [r for r in d["runs"] if r["ok"]]
            m = np.array([r["mse_prefix"] for r in ok])
            keep = [r for r, v in zip(ok, m) if v < 1.01 * m.min()]
            if len(keep) < 3:
                continue
            th = np.array([r["theta"] for r in keep])
            for i, n in enumerate(d["names"]):
                agg.setdefault(n, []).append(th[:, i].max() / th[:, i].min())
        names = sorted(agg, key=lambda n: -np.median(agg[n]))
        vals = [np.median(agg[n]) for n in names]
        # one colour per parameter CLASS, identical in both panels, so the legend holds
        cols = ["#c0392b" if n in LIZARRALDE_BOUNDS else
                ("#e8a33d" if n in CLIMATE_FREE_RATES else FREE_COLOR) for n in names]
        ax.barh(np.arange(len(names)), vals, color=cols, height=0.72)
        ax.set_yticks(np.arange(len(names)), names, fontsize=5.5)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.axvline(1.0, color=INK, lw=0.7)
        ax.set_xlabel("median spread (max/min)")
        ax.set_title(f"{model} model", pad=3)
        tidy(ax)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#c0392b", label="published interval"),
                        Patch(color="#e8a33d", label="climate band"),
                        Patch(color=FREE_COLOR, label="free (IC / scale)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("practical identifiability: how far a parameter moves at equal fit quality", y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    return save(fig, "multistart/identifiability.png", bbox_inches="tight")


def published_rates(R):
    """Each window's best full-window rates against Lizarralde's published intervals."""
    keys = order(R["plain"])
    ps = [p for p in R["plain"][keys[0]]["theta_names"] if p in LIZARRALDE_BOUNDS]
    fig, axes = plt.subplots(1, len(ps), figsize=(TEXT_WIDTH, TEXT_WIDTH * 0.40), sharey=False)
    for ax, p in zip(axes, ps):
        a, b = LIZARRALDE_BOUNDS[p]
        ax.axhspan(a, b, color="#dce9f7", zorder=0, label="published interval")
        for x, model in enumerate(MODELS):
            if p not in R[model][keys[0]]["theta_names"]:
                continue
            v = [dict(zip(R[model][k]["theta_names"],
                          R[model][k]["prefixes"][-1]["theta"]))[p] for k in keys]
            st = STYLE[model == "climate"]
            ax.scatter(np.full(len(v), x) + np.random.default_rng(1).normal(0, 0.06, len(v)),
                       v, s=4.5, color=st["color"], lw=0, label=st["label"])
        ax.set_yscale("log")
        ax.set_title(p, pad=2)
        ax.set_xticks(range(len(MODELS)), ["plain", "climate"], fontsize=5.5,
                      rotation=45, ha="right")
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        tidy(ax)
    axes[0].set_ylabel("fitted value (per week)")
    # mu_m has no climate analogue, so the first panel alone misses that legend entry
    seen = {}
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.11))
    fig.suptitle("best full-window fit: rates against the published intervals\n"
                 "(mu_m has no climate analogue)", y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    return save(fig, "multistart/published_rates.png", bbox_inches="tight")


def main():
    setup_fonts()
    R = {m: load(m) for m in MODELS}
    _TITLES.update({k: window_label(j) for k, j in R["plain"].items()})
    paths = [identifiability(R), published_rates(R)]
    for q in paths:
        print(f"  {q}")
    return paths


if __name__ == "__main__":
    main()
