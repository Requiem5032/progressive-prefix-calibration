"""Export the exact window, box and LHS start points so MATLAB optimizes identical starts.

    # The published-interval box of the multistart baseline, either model
    python -m scripts.export_for_matlab --model climate --bounds lizarralde \
        --widen 1 --widen-band 100 --seed 42 --starts 100 \
        --iso MYS --window 2016-11-14 --scale admin0 \
        --ref-json results/analysis/python_vs_matlab/transform-the-response/ms_python_climate.json \
        --out results/analysis/python_vs_matlab/transform-the-response/bench_climate.mat

Writes a .mat that matlab/bench_solver.m and matlab/bench_multistart.m load. The box and
the LHS design are built by scripts/multistart_lhs.py's own functions with the same seed,
so start k is start k on both sides. Climate: the weather of the full window (prefix_weather
at t = T, i.e. all observed), float32-rounded as the Python integrator sees it.

`theta_test` (rows) are the parameter vectors of the solver-only comparison: the literature
start, the best Python fit (from --ref-json, if given), then exp() of every LHS start.
"""
import argparse, os, sys, json, glob
import numpy as np
from scipy.io import savemat
from scipy.stats import qmc
import torch

sys.path.insert(0, os.getcwd())
import main as M
from scripts import multistart_lhs as MS

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["plain", "climate"], default="plain")
p.add_argument("--bounds", choices=["lizarralde"], default="lizarralde")
p.add_argument("--starts", type=int, default=100)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--widen", type=float, default=1.0)
p.add_argument("--widen-band", type=float, default=100.0)
p.add_argument("--climate-band", type=float, default=MS.CLIMATE_BAND)
p.add_argument("--frac", type=float, default=1.0)
p.add_argument("--iso", default=None)
p.add_argument("--admin1", default=None)
p.add_argument("--window", default=None)
p.add_argument("--scale", default=None)
p.add_argument("--ref-json", default=None, help="multistart_lhs output whose best theta is a test point")
p.add_argument("--out", default=None)
p.add_argument("--loss", choices=M.LOSSES, default=M.DEFAULT_LOSS,
               help="stored in the .mat; bench_multistart.m fits in that loss (main.py --loss)")
p.add_argument("--ic-hi", type=float, default=None,
               help="upper box edge = start * IC_HI for the parameters with neither a published interval nor\n"
                    "the climate band (the 7 ICs, and Lambda in the plain model); default: symmetric band")
a = p.parse_args()

iso, admin1, window, scale = M.TEST_WINDOW
iso, admin1 = a.iso or iso, a.admin1 or admin1
window, scale = a.window or window, a.scale or scale
climate = a.model == "climate"
names = list(M.M3_CLIMATE_LEARNABLE_PARAMS if climate else M.M3_LEARNABLE_PARAMS)
init = np.asarray(M._THETA_INIT_VALUES_CLIMATE if climate else M._THETA_INIT_VALUES_PLAIN, dtype=float)

n_src = 0  # kept for the .mat field below; the box is the published-interval one
lo, hi = MS.bounds_lizarralde(names, init, a.widen, a.widen_band, a.climate_band)
if a.ic_hi is not None:  # widen only the upper edge of the scale-free band
    for i, n in enumerate(names):
        if n not in MS.LIZARRALDE_BOUNDS and n not in MS.CLIMATE_FREE_RATES:
            hi[i] = init[i] * a.ic_hi
zlo, zhi = np.log(lo), np.log(hi)

# Identical LHS construction to multistart_lhs.main(), so start k is start k on both sides.
lhs = qmc.LatinHypercube(d=len(names), seed=a.seed).random(a.starts)
z0s = zlo + lhs * (zhi - zlo)

MS._init(a.model, iso, admin1, window, scale, a.frac, 2000)
y, T, t = MS._CTX["y"], MS._CTX["T"], MS._CTX["t"]

theta_ref = init.copy()
with torch.no_grad():
    inc_ref = MS._pred_inc(torch.tensor(theta_ref, dtype=torch.float32)).numpy()

# A FITTED theta, where the trajectory is O(y) rather than decaying to ~0, so a relative
# comparison is meaningful.
theta_best = inc_best = None
ref = a.ref_json
if ref:
    _runs = [r for r in json.load(open(ref))["runs"] if r.get("ok")]
    theta_best = np.asarray(min(_runs, key=lambda r: r["mse_window"])["theta"], dtype=float)
    with torch.no_grad():
        inc_best = MS._pred_inc(torch.tensor(theta_best, dtype=torch.float32)).numpy()

rows = [theta_ref] + ([theta_best] if theta_best is not None else []) + list(np.exp(z0s))
labels = ["literature_start"] + (["python_best"] if theta_best is not None else []) + \
         [f"lhs_start_{k}" for k in range(a.starts)]

d = {
    "model": a.model, "y": y.astype(float), "T": float(T), "t": float(t),
    "z0s": z0s.astype(float), "zlo": zlo.astype(float), "zhi": zhi.astype(float),
    "theta_ref": theta_ref, "inc_ref": inc_ref.astype(float),
    "names": np.array(names, dtype=object), "widen": float(a.widen), "seed": float(a.seed),
    "bounds_mode": a.bounds, "widen_band": float(a.widen_band), "climate_band": float(a.climate_band),
    "bounds_source_fits": float(n_src),
    "theta_best": theta_best if theta_best is not None else np.zeros(0),
    "inc_best": inc_best.astype(float) if inc_best is not None else np.zeros(0),
    "theta_test": np.array(rows, dtype=float), "test_labels": np.array(labels, dtype=object),
    "window": np.array([iso, admin1, window], dtype=object),
    "loss": a.loss, "ic_hi": float(a.ic_hi) if a.ic_hi is not None else np.zeros(0),
}
if climate:  # what the Python integrator actually sees: float32 weather
    d["temp"] = MS._CTX["temp"].numpy().astype(float)
    d["rain"] = MS._CTX["rain"].numpy().astype(float)
else:
    d["temp"] = np.zeros(0); d["rain"] = np.zeros(0)

out = a.out or "matlab/bench_data.mat"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
savemat(out, d)
print(f"wrote {out}")
print(f"  {a.model}: window {iso}/{admin1}/{window}  T={T}  t={t}  {len(names)} params")
print(f"  {a.starts} starts, seed {a.seed}, bounds {a.bounds} (widen {a.widen:g}, band x{a.widen_band:g}"
      + (f", IC upper edge start x {a.ic_hi:g}" if a.ic_hi is not None else "") + f"), loss {a.loss}")
print(f"  theta_ref MSE (python) {np.mean((inc_ref - y) ** 2):.6f}"
      + (f"; python best MSE {np.mean((inc_best - y) ** 2):.6f}" if inc_best is not None else ""))
print(f"  {len(rows)} solver test points")
