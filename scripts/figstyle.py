"""The one place figures get their look, their size and their output path.

Everything shared lives here; figure_io.py owns where files go.

Import from here, never redefine:

    from scripts.figstyle import DPI, INK, STYLE, TEXT_WIDTH, save, setup_fonts, tidy

Resolution is DRAFT (120 dpi) unless asked for: 600 dpi is for publishing only. Use
`python -m scripts.make_figures --publish`, or FIG_DPI=600 for a single script. save() picks
it up automatically.

Adding a figure: write the function, then register it in scripts/make_figures.py so
`python -m scripts.make_figures` reproduces every figure in the project in one command.

Run from the repository root:  python -m scripts.figstyle    # prints the palette and the method styles
"""
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from scripts.figure_io import (  # noqa: F401  (re-exported)
    DPI, DRAFT_DPI, PUBLISH_DPI, figure_path, publishing)

# ── Page geometry ─────────────────────────────────────────────────
TEXT_WIDTH = 5.15  # inches (370 pt)

# ── Palette ───────────────────────────────────────────────────────
# Categorical slots 1-2 of the dataviz reference palette (validated: CVD dE 24.7);
# marker shape is the secondary encoding, so the figures also read in grayscale.
STYLE = {False: dict(color="#2a78d6", marker="o", label="plain model"),
         True: dict(color="#eb6834", marker="^", label="climate-forced model")}
BAR_FITTED, BAR_UNFITTED = "#9DAAB4", "#DCE1E5"
INK, MUTED = "#1f1f1f", "#6b6b6b"

# ── Methods ───────────────────────────────────────────────────────
# multistart is not a trained method: it is scipy least_squares from many starts
# (scripts/multistart_lhs.py), written into the same results.json shape by
# scripts/multistart_to_results.py. It is drawn only where it is asked for.
LABELS = {"cnn": "CNN", "gru": "GRU", "transformer": "Transformer", "fnn": "FNN",
          "multistart": "Multistart"}
SHORT = {"cnn": "CNN", "gru": "GRU", "transformer": "Transformer", "fnn": "FNN", "multistart": "MS"}
METHOD_STYLE = {"cnn": dict(color="#c0504d", lw=0.8),
                "gru": dict(color=INK, lw=0.8, ls=(0, (3, 1.2))),
                "transformer": dict(color="#3a9e5c", lw=0.8),
                "fnn": dict(color="#8a5cc2", lw=0.8, ls=(0, (1, 1))),
                "multistart": dict(color="#e08214", lw=1.2, ls=(0, (5, 1.5)))}

# ── Formatters ────────────────────────────────────────────────────
KFMT = FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")


def setup_fonts():
    """Figure type sizes. Call once per script, before drawing."""
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7})


def tidy(ax):
    """Drop the top and right spines and tighten the ticks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, pad=1.5)


def merged_legend(fig, axes, order, **kw):
    """One figure legend from the labelled artists of several axes, in the given label order."""
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    keep = [labels.index(k) for k in order if k in labels]
    fig.legend([handles[i] for i in keep], [labels[i] for i in keep], frameon=False, **kw)


def save(fig, rel, *, suffix="", close=True, **savefig_kw):
    """Write fig to results/figures/{rel} at DPI and return its path.

    rel     path under results/figures/, '/'-separated.
    suffix  inserted before the extension, for variants of a figure that must not overwrite
            the original (e.g. '_with_multistart').
    """
    if suffix:
        stem, ext = os.path.splitext(rel)
        rel = stem + suffix + ext
    path = figure_path(*rel.split("/"))
    fig.savefig(path, dpi=DPI, **savefig_kw)
    if close:
        plt.close(fig)
    return path


if __name__ == "__main__":
    print(f"DPI {DPI} ({'publication' if publishing() else 'draft'}; "
          f"draft {DRAFT_DPI}, publish {PUBLISH_DPI})   TEXT_WIDTH {TEXT_WIDTH} in")
    print("model styles:")
    for k, v in STYLE.items():
        print(f"  climate={k}: {v}")
    print("method styles:")
    for m, v in METHOD_STYLE.items():
        print(f"  {m:14s} {LABELS[m]:14s} {v}")
