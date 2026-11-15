"""Shared calibration utilities for the 2-most-recent-epi-years,
progressive-prefix design against plain Model 3 (no climate forcing).

main.py uses PLOT_DIVERGE_MSE_THRESHOLD and diverged() from here; the epidemic-window
design itself, including climate forcing, lives in main.py.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from src.odecore.functions_m3 import integrate_m3_batched

_DATA_DIR = "data/opendengue"

PREFIXES = list(range(4, 53, 4))  # 4, 8, 12, ..., 52
PLOT_DIVERGE_MSE_THRESHOLD = 10.0  # curves are hidden past this full-year MSE; naive-mean baseline (1.0) is still drawn as a reference line


def load_epi_years(iso, admin1):
    """Load 2 most recent epi years for one location from OpenDengue."""
    meta = pd.read_csv(f"{_DATA_DIR}/metadata.csv")
    npz = np.load(f"{_DATA_DIR}/trajectories.npz", allow_pickle=True)

    subset = meta[(meta["iso"] == iso) & (meta["admin1"] == admin1)]
    years = sorted(subset["iso_year"].unique())
    if len(years) < 2:
        raise ValueError(f"{iso}/{admin1}: only {len(years)} years, need >=2")

    y1, y2 = years[-2], years[-1]
    idx1 = subset[subset["iso_year"] == y1].index[0]
    idx2 = subset[subset["iso_year"] == y2].index[0]

    out = {}
    for label, idx, yr in [("year1", idx1, y1), ("year2", idx2, y2)]:
        out[label] = {
            "year": yr,
            "cases": np.asarray(npz["cases"][idx], dtype=np.float64),
            "norm":  np.asarray(npz["norm_inc"][idx], dtype=np.float64),
            "prior": float(npz["prior_means"][idx]),
        }
    out["iso"] = iso
    out["admin1"] = admin1
    return out


def evaluate_on_year(theta, norm_target):
    """Compute MSE on full 52-week plain-Model-3 trajectory vs full-year target.

    Rejects numerically blown-up-but-finite predictions: isfinite() alone
    lets through values like 1e21 (still under float32's ~3.4e38 ceiling)
    that are physically nonsensical given observed normalized incidence
    stays within a few x10 of 1.0 everywhere.
    """
    target = torch.as_tensor(norm_target, dtype=torch.float32)
    T_full = 52
    with torch.no_grad():
        try:
            pred_cum = integrate_m3_batched(theta.unsqueeze(0), T_full).squeeze(0)
            pred_inc = torch.diff(pred_cum, prepend=torch.zeros(1))
            if not torch.isfinite(pred_inc).all():
                return float("nan"), None
            scale = max(float(target.abs().max()), 1.0)
            if float(pred_inc.abs().max()) > 100 * scale:
                return float("nan"), None
            return nn.MSELoss()(pred_inc[:len(target)], target).item(), pred_inc.numpy()
        except Exception:
            return float("nan"), None


def diverged(res):
    """A prefix counts as diverged unless its full_mse is finite and under
    PLOT_DIVERGE_MSE_THRESHOLD -- keeps wild fits from stretching the y-axis
    and hiding the genuinely good ones."""
    mse = res.get("full_mse")
    if res["pred"] is None or mse is None or not np.isfinite(mse):
        return True
    return not (mse < PLOT_DIVERGE_MSE_THRESHOLD)


def plot_fits_overlay(all_results, data, loc_name, save_path):
    """Single figure, one subplot per epi year: observed bars + every
    prefix's full-year fitted curve overlaid, colored by prefix length.
    See diverged() for the not-shown criterion."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    cmap = plt.cm.viridis
    cnorm = plt.Normalize(vmin=min(PREFIXES), vmax=max(PREFIXES))

    for ax, key in zip(axes, ["year1", "year2"]):
        r = all_results[key]
        yr = data[key]["year"]
        target = data[key]["norm"]
        T = len(target)
        weeks = range(1, T + 1)
        ax.bar(weeks, target, width=0.6, color="#B0BEC5", alpha=0.6, label="Observed", zorder=1)

        n_diverged = sum(1 for res in r if diverged(res))
        for res in r:
            if diverged(res):
                continue
            ax.plot(weeks, res["pred"], color=cmap(cnorm(res["prefix"])),
                     linewidth=1.2, alpha=0.85, zorder=2)

        ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5, zorder=0)
        title = f"{loc_name} — {yr}"
        if n_diverged:
            title += f"  ({n_diverged}/{len(r)} prefixes diverged, not shown)"
        ax.set_title(title)
        ax.set_ylabel("Normalized incident")
        ax.legend(loc="upper right"); ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Epi week")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=cnorm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, pad=0.02)
    cbar.set_label("Weeks used for calibration (prefix length)")
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
