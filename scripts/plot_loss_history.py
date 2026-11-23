"""Training-loss histories of the epidemic-window fits (hand-set windows, log1p target).

For each network (CNN, GRU, Transformer, FNN) and model (plain, climate-forced), reads
every results/fits/transform-the-response/{method}/{plain|climate}/*/results.json and plots the per-epoch training loss
(loss_hist) of the four prefixes, with a dot at the kept epoch (best_epoch). Skipped epochs (None)
are left as gaps. No figure titles; grid panels are
labelled with the location's full name and the window's years. Writes, under
results/figures/loss_history/{method}/{plain|climate}/,

  {window}.png       -- one window
  _all_windows.png   -- 4 x 5 grid, one panel per window

Run from the repository root:  python -m scripts.plot_loss_history
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.figure_io import DPI
from scripts.epiwindow_results import label

FITS = os.path.join("results", "fits", "transform-the-response")
OUT = os.path.join("results", "figures", "loss_history")
# The four networks only: the multistart baseline has no epoch loop (its fits are MATLAB
# trust-region runs, so results.json carries no loss_hist).
METHODS = ["cnn", "gru", "transformer", "fnn"]
MODELS = ["plain", "climate"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
LABELS = ["50 %", "67 %", "83 %", "100 %"]
YLABEL = "Training loss"


def plot_prefixes(ax, res, ms):
    for k, p in enumerate(res["prefixes"]):
        loss = np.array([np.nan if x is None else x for x in p["loss_hist"]], float)
        ax.plot(loss, color=COLORS[k], lw=1, label=f"{LABELS[k]} (t={p['prefix']})")
        b = p["best_epoch"]
        ax.plot(b, loss[b], "o", color=COLORS[k], ms=ms)
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")


def summary(model):
    """One legible figure per model version: median training loss over the 20 windows, one panel
    per prefix and one curve per network, with a marker at the median kept epoch. The 4 x 5 grids
    below are per method and unreadable at a paper's text width; this is the cross-method view."""
    from scripts.figstyle import LABELS as MLABELS, METHOD_STYLE, TEXT_WIDTH, merged_legend, setup_fonts, tidy
    setup_fonts()
    curves, kept = {}, {}
    for m in METHODS:
        files = sorted(glob.glob(os.path.join(FITS, m, model, "*", "results.json")))
        if not files:
            return None
        per_prefix = [[] for _ in range(4)]
        best = [[] for _ in range(4)]
        for f in files:
            with open(f) as fh:
                res = json.load(fh)
            for k, pr in enumerate(res["prefixes"]):
                per_prefix[k].append([np.nan if x is None else x for x in pr["loss_hist"]])
                best[k].append(pr["best_epoch"])
        # windows may stop at different epochs: pad with NaN and take the median where defined
        curves[m] = []
        for k in range(4):
            n = max(len(x) for x in per_prefix[k])
            a = np.full((len(per_prefix[k]), n), np.nan)
            for i, x in enumerate(per_prefix[k]):
                a[i, :len(x)] = x
            curves[m].append(np.nanmedian(a, axis=0))
        kept[m] = [int(np.median(b)) for b in best]

    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, TEXT_WIDTH * 0.78), sharex=True, sharey=True)
    for k, ax in enumerate(axes.ravel()):
        for m in METHODS:
            y = curves[m][k]
            ax.plot(y, label=MLABELS[m] if k == 0 else None, **METHOD_STYLE[m])
            e = min(kept[m][k], len(y) - 1)
            ax.plot(e, y[e], "o", ms=3, color=METHOD_STYLE[m]["color"])
        ax.set_yscale("log")
        ax.set_title(f"{LABELS[k]} of the window", fontsize=8)
        tidy(ax)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel(YLABEL)
    merged_legend(fig, axes.ravel(), [MLABELS[m] for m in METHODS],
                  loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=8)
    fig.subplots_adjust(top=0.86)
    out = os.path.join(OUT, f"_summary_{model}.png")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return out


def main():
    for model in MODELS:
        summary(model)
    for method in METHODS:
        for model in MODELS:
            files = sorted(glob.glob(os.path.join(FITS, method, model, "*", "results.json")))
            if not files:
                print(f"no results in {os.path.join(FITS, method, model)}, skipped")
                continue
            out = os.path.join(OUT, method, model)
            os.makedirs(out, exist_ok=True)
            fig, axes = plt.subplots(4, 5, figsize=(22, 15), sharex=True)
            axes = axes.ravel()
            for ax, f in zip(axes, files):
                with open(f) as fh:
                    res = json.load(fh)
                window = os.path.basename(os.path.dirname(f))
                plot_prefixes(ax, res, ms=4)
                ax.set_title(label(res).replace("--", "–"), fontsize=10)
                ax.legend(fontsize=7)

                fig1, ax1 = plt.subplots(figsize=(8, 5))
                plot_prefixes(ax1, res, ms=5)
                ax1.legend(fontsize=8)
                ax1.set_xlabel("Epoch")
                ax1.set_ylabel(YLABEL)
                fig1.tight_layout()
                fig1.savefig(os.path.join(out, f"{window}.png"), dpi=DPI)
                plt.close(fig1)
            for ax in axes[15:]:
                ax.set_xlabel("Epoch")
            for ax in axes[::5]:
                ax.set_ylabel(YLABEL)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "_all_windows.png"), dpi=DPI)
            plt.close(fig)
            print(f"{out}/ ({len(files)} windows + _all_windows.png)")


if __name__ == "__main__":
    main()
