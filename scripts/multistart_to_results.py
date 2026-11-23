"""Re-express the multistart sweeps as results.json files, one per window per model.

The multistart driver writes one JSON per (window, prefix) holding every start's theta and
MSE (results/analysis/multistart/transform-the-response/pubrates_allwindows{,_climate}/). The results reader expects a
different shape: results/fits/transform-the-response/{method}/{plain,climate}/{window}/results.json, four prefixes
in one file, each carrying the evaluation series `pred` so any error can be recomputed
without refitting (see scripts/epiwindow_results.py). This script converts the first
into the second so multistart sits beside the four networks under the same
reader and the same figures.

`pred` is not stored by the driver, so it is recomputed here with ONE forward solve per
prefix, through multistart_lhs's own _init/_pred_inc -- the same context, weather and solver
tolerances the fit used, so pred is the kept theta's own evaluation, not a re-fit.

Fields that have no multistart analogue are null, not faked: loss_hist, best_epoch and the
per-epoch solver histories belong to AdamW's epoch loop. Multistart-specific facts go in a
`multistart` block per prefix (starts, converged, the chosen start, the start-MSE quantiles,
how many starts land within 1 % and 10 % of the best) and a `box` block per file.

cal_mse is the best start's own MSE on weeks 1..t -- the quantity the search minimizes, with
cal_mse_kind "best_of_starts". NOTE this is NOT the driver's best_mse_prefix field, which is
the prefix MSE of the vector minimizing the WINDOW MSE; the two differ whenever t < T.
Selecting by the prefix MSE is also the only choice free of leakage: the window MSE reads
the weeks after t, which the fit is not allowed to see.

Two sources, the same output shape (--source):

- `python`  the scipy sweep in results/analysis/multistart/transform-the-response/pubrates_allwindows{,_climate}/.
- `matlab`  MATLAB lsqcurvefit (matlab/run_allwindows.m) in
            results/analysis/python_vs_matlab/transform-the-response/allwindows_rtol1e-8_central/, one
            ms_*.mat per window x prefix x model, with the box and t/T read back from the
            exporter's bench_*.mat. The MATLAB run is the baseline of record for the paper
; the Python sweep is its cross-check. `pred`, `cal_mse` and
            `full_mse` are recomputed here in torch at the project tolerance for both
            sources, so the stored trajectories sit on the same numerical footing as the
            networks' -- never ode45's own output. `multistart.lm_fallback` marks the runs
            where t < the number of parameters: lsqcurvefit then falls back from
            trust-region-reflective to Levenberg-Marquardt, which does not enforce the box
            (7 of 160 runs, all at the 1/2 prefix).

Run from the repository root:  python -m scripts.multistart_to_results [--model plain|climate|both]
                   python -m scripts.multistart_to_results --source matlab [--partial]
                   python -m scripts.multistart_to_results --source matlab --loss transform-both-sides

--loss transform-both-sides (2026-11-20, MATLAB only): reads
results/analysis/python_vs_matlab/transform-both-sides/allwindows{,_rtol1e-8_central}/ and writes
results/fits/transform-both-sides/multistart/. As in main.py, `pred` is in log1p space
(main._in_target_space of the forward solve) and the ODE output itself is stored as `pred_ode_output`.
"""
import argparse
import datetime as dt
import glob
import json
import os
from collections import Counter

import numpy as np
import torch
from scipy.io import loadmat

import main as M
from scripts import multistart_lhs as MS
from scripts.export_matlab_allwindows import OUT as BENCH_DIR, out_dir as bench_dir

SRC = {"plain": "results/analysis/multistart/transform-the-response/pubrates_allwindows",
       "climate": "results/analysis/multistart/transform-the-response/pubrates_allwindows_climate"}
TIERS = [("f050", 0.5), ("f067", 2 / 3), ("f083", 5 / 6), ("full", 1.0)]
OUT_ROOT = os.path.join("results", "fits", "transform-the-response", "multistart")
# matlab/run_allwindows.m with ode45 RelTol 1e-8 and central differences: the
# configuration that fits the climate-forced model.
MATLAB_MS_DIR = "results/analysis/python_vs_matlab/transform-the-response/allwindows_rtol1e-8_central"
MATLAB_SEED = 42        # scripts/export_matlab_allwindows.py --seed 42


def matlab_ms_dir(loss=M.DEFAULT_LOSS):
    return f"results/analysis/python_vs_matlab/{loss}/allwindows_rtol1e-8_central"
QUANTILES = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 1.0]


def tier_of(path):
    return path[-9:-5] if path[-9:-5] in ("f050", "f067", "f083") else "full"


def collect(model):
    """{(iso, admin1, window): {tier: driver_json}}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(SRC[model], "*.json"))):
        d = json.load(open(f))
        out.setdefault(tuple(d["window"]), {})[tier_of(f)] = d
    return out


def prefix_record(d, frac, model, key):
    """One prefix entry, with pred from a single forward solve of the best start's theta."""
    iso, admin1, window = key
    ok = [r for r in d["runs"] if r["ok"]]
    best = min(ok, key=lambda r: r["mse_prefix"])
    MS._init(model, iso, admin1, window, d.get("scale"), frac, d["max_steps"],
             tol=1e-10)
    t, T = MS._CTX["t"], MS._CTX["T"]
    assert t == d["t"] and T == d["T"], (key, frac, t, d["t"], T, d["T"])
    y = MS._CTX["y"]
    with torch.no_grad():
        pred = MS._pred_inc(torch.as_tensor(best["theta"], dtype=torch.float32)).numpy()
    pred = np.asarray(pred, dtype=float)
    m = np.array([r["mse_prefix"] for r in ok])
    q = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 1.0]
    return {
        "prefix": t,
        "cal_mse": float(np.mean((pred[:t] - y[:t]) ** 2)),
        "full_mse": float(np.mean((pred - y) ** 2)),
        "pred": pred.tolist(),
        "target": y.tolist(),
        "theta": [float(x) for x in best["theta"]],
        "target_space": "log1p_cases",
        "cal_mse_kind": "best_of_starts",
        # AdamW-only concepts; multistart has no epoch loop.
        "loss_hist": None,
        "best_epoch": None,
        "n_skipped_epochs": None,
        "n_capped_epochs": None,
        "stopped_epoch": None,
        "solver_steps_hist_shared": None,
        "solver_nfe_hist_shared": None,
        "elapsed_seconds_shared": float(d["elapsed_s"]),
        "multistart": {
            "starts": d["starts"],
            "converged": d["ok"],
            "failed": d["failed"],
            "best_start": int(best["start"]),
            "best_mse_prefix": float(best["mse_prefix"]),
            "best_mse_window": float(best["mse_window"]),
            "nfev": best["nfev"],
            "njev": best["njev"],
            "status": best["status"],
            "within_1pct": int((m < 1.01 * m.min()).sum()),
            "within_10pct": int((m < 1.10 * m.min()).sum()),
            "start_mse_quantiles": {str(k): float(np.quantile(m, k)) for k in q},
            "median_nfev": float(d["median_nfev"]),
            "median_run_s": float(d["median_run_s"]),
            "cpu_s": float(d["cpu_s"]),
        },
    }


def collect_matlab(model, ms_dir, bench=BENCH_DIR):
    """{(iso, admin1, window): {tier: (ms_path, bench_path, scale)}}, runs that exist."""
    out = {}
    for iso, admin1, window, scale in M.LOCATIONS_EPIDEMIC_WINDOWS:
        for tag, _ in TIERS:
            stem = f"{model}_{iso}_{admin1.replace(' ', '-')}_{window}_{tag}"
            ms, bp = f"{ms_dir}/ms_{stem}.mat", f"{bench}/bench_{stem}.mat"
            if os.path.exists(ms) and os.path.exists(bp):
                out.setdefault((iso, admin1, window), {})[tag] = (ms, bp, scale)
    return out


def prefix_record_matlab(paths, frac, model, key, loss=M.DEFAULT_LOSS):
    """One prefix entry from a MATLAB run, in the same shape as prefix_record()."""
    ms_path, bench_path, scale = paths
    iso, admin1, window = key
    ML, D = loadmat(ms_path, squeeze_me=True), loadmat(bench_path, squeeze_me=True)
    MS._init(model, iso, admin1, window, scale, frac, 2000, tol=float(ML["lstol"]))
    t, T, y = MS._CTX["t"], MS._CTX["T"], MS._CTX["y"]
    assert (int(D["t"]), int(D["T"])) == (t, T), (key, frac, D["t"], t, D["T"], T)
    assert [str(s) for s in np.atleast_1d(D["names"])] == MS._CTX["names"], (key, "parameter order")
    ms_loss = str(ML["loss"]) if "loss" in ML else M.DEFAULT_LOSS
    assert ms_loss == loss, (ms_path, ms_loss, loss)

    m = np.atleast_1d(ML["mse_prefix"]).astype(float)   # weeks 1..t: what the search minimizes
    mw = np.atleast_1d(ML["mse"]).astype(float)         # whole window: reporting only
    iters = np.atleast_1d(ML["iters"]).astype(float)
    nfev = np.atleast_1d(ML["nfev"]).astype(float)
    flags = np.atleast_1d(ML["flag"]).astype(float)
    secs = np.atleast_1d(ML["secs"]).astype(float)
    ok = np.isfinite(m)
    if not ok.any():
        raise RuntimeError(f"{ms_path}: no start converged")
    k = int(np.nanargmin(np.where(ok, m, np.inf)))      # best start by PREFIX MSE, no leakage
    theta = np.asarray(ML["thetas"], dtype=float)[k]
    with torch.no_grad():
        inc = MS._pred_inc(torch.as_tensor(theta, dtype=torch.float32))
        pred = np.asarray(M._in_target_space(inc, loss).numpy(), dtype=float)
        inc = np.asarray(inc.numpy(), dtype=float)
    mok = m[ok]
    rec = {
        "prefix": t,
        "cal_mse": float(np.mean((pred[:t] - y[:t]) ** 2)),
        "full_mse": float(np.mean((pred - y) ** 2)),
        "pred": pred.tolist(),
        "target": y.tolist(),
        "theta": [float(x) for x in theta],
        "target_space": "log1p_cases",
        "cal_mse_kind": "best_of_starts",
        # AdamW-only concepts; multistart has no epoch loop.
        "loss_hist": None,
        "best_epoch": None,
        "n_skipped_epochs": None,
        "n_capped_epochs": None,
        "stopped_epoch": None,
        "solver_steps_hist_shared": None,
        "solver_nfe_hist_shared": None,
        "elapsed_seconds_shared": float(ML["wall"]),
        "cpu_seconds_shared": float(np.nansum(secs)),
        "multistart": {
            "starts": int(ML["nstarts"]),
            "converged": int(ok.sum()),
            "failed": int((~ok).sum()),
            "best_start": k,
            "best_mse_prefix": float(m[k]),
            "best_mse_window": float(mw[k]),
            "best_mse_window_ode45": float(mw[k]),   # MATLAB's own number; full_mse is the torch one
            "nfev": None if not np.isfinite(nfev[k]) else int(nfev[k]),
            "iterations": None if not np.isfinite(iters[k]) else int(iters[k]),
            "status": None if not np.isfinite(flags[k]) else int(flags[k]),
            "within_1pct": int((mok < 1.01 * mok.min()).sum()),
            "within_10pct": int((mok < 1.10 * mok.min()).sum()),
            "start_mse_quantiles": {str(q): float(np.quantile(mok, q)) for q in QUANTILES},
            "median_nfev": float(np.nanmedian(nfev)),
            "median_iterations": float(np.nanmedian(iters)),
            "capped_starts": int(np.sum(iters >= int(ML["maxnfev"]))),
            "exitflags": {str(f): c for f, c in sorted(Counter(int(x) for x in flags[np.isfinite(flags)]).items())},
            "median_run_s": float(np.nanmedian(secs)),
            "cpu_s": float(np.nansum(secs)),
            "wall_s": float(ML["wall"]),
            "workers": int(ML["nworkers"]),
            "fd_type": str(ML["fdtype"]) if "fdtype" in ML else "forward",
            "fd_step": float(ML["fdstep"]),
            "search_rtol": float(ML["odertol"]) if "odertol" in ML else 1e-5,
            "tol": float(ML["lstol"]),
            "max_iterations": int(ML["maxnfev"]),
            "lm_fallback": bool(t < len(MS._CTX["names"])),
            "source_mat": os.path.relpath(ms_path),
        },
    }
    if loss != M.DEFAULT_LOSS:
        rec["pred_ode_output"] = inc.tolist()
    return rec


def _meta_python(any_d, climate):
    """Per-file fields that come from the source, not from the window."""
    return {
        "scale": any_d.get("scale"),
        "seed": any_d["seed"],
        "max_solver_steps": any_d["max_steps"],
        "optimizer": "scipy.optimize.least_squares(method='trf')",
        "box": {
            "mode": any_d["bounds_mode"],
            "widen": any_d["widen"],
            "widen_band": any_d["widen_band"],
            "scale_band": any_d["scale_band"],
            "climate_band": MS.CLIMATE_BAND if climate else None,
            "lo": any_d["bounds_lo"], "hi": any_d["bounds_hi"],
            "lizarralde_bounded": any_d["lizarralde_bounded"],
        },
    }


def _meta_matlab(paths, climate):
    """Same, from the exporter's bench file: the box MATLAB was given (exp of the z box)."""
    _, bench_path, scale = paths
    D = loadmat(bench_path, squeeze_me=True)
    return {
        "scale": scale,
        "seed": MATLAB_SEED,
        "max_solver_steps": None,            # ode45 is not step-capped
        "optimizer": "MATLAB lsqcurvefit(Algorithm='trust-region-reflective')",
        "box": {
            "mode": "lizarralde",            # export_matlab_allwindows.py: --bounds lizarralde
            "widen": 1.0, "widen_band": 100.0,
            "ic_hi": float(D["ic_hi"]) if "ic_hi" in D and np.size(D["ic_hi"]) else None,
            "scale_band": MS.SCALE_BAND,
            "climate_band": MS.CLIMATE_BAND if climate else None,
            "lo": np.exp(np.atleast_1d(D["zlo"]).astype(float)).tolist(),
            "hi": np.exp(np.atleast_1d(D["zhi"]).astype(float)).tolist(),
            "lizarralde_bounded": [n in MS.LIZARRALDE_BOUNDS for n in
                                   [str(s) for s in np.atleast_1d(D["names"])]],
        },
    }


def convert(model, source="python", ms_dir=MATLAB_MS_DIR, out_root=OUT_ROOT,
            partial=False, verbose=True, loss=M.DEFAULT_LOSS):
    climate = model == "climate"
    names = list(M.M3_CLIMATE_LEARNABLE_PARAMS if climate else M.M3_LEARNABLE_PARAMS)
    assert source == "matlab" or loss == M.DEFAULT_LOSS, "transform-both-sides exists only for --source matlab"
    groups = collect(model) if source == "python" else collect_matlab(model, ms_dir, bench_dir(loss))
    out_dir = os.path.join(out_root, model)
    n = 0
    for key, by_tier in sorted(groups.items()):
        iso, admin1, window = key
        tiers = [(tag, frac) for tag, frac in TIERS if tag in by_tier]
        if len(tiers) < len(TIERS):
            assert source == "matlab" and partial, (key, sorted(by_tier))
            if verbose:
                print(f"  {iso}_{admin1}_{window}: only {len(tiers)}/{len(TIERS)} prefixes", flush=True)
        if source == "python":
            any_d = by_tier["full"]
            assert list(any_d["names"]) == names, (key, any_d["names"])
            meta = _meta_python(any_d, climate)
            prefixes = [prefix_record(by_tier[tag], frac, model, key) for tag, frac in tiers]
        else:
            meta = _meta_matlab(by_tier[tiers[-1][0]], climate)
            prefixes = [prefix_record_matlab(by_tier[tag], frac, model, key, loss) for tag, frac in tiers]
        d0 = M.load_window(iso, admin1, window, climate=climate, scale=meta["scale"])
        slug = f"{iso}_{admin1.replace(' ', '_')}_{window}"
        j = {
            "schema_version": 7 if climate else 6,
            "iso": iso, "admin1": admin1, "year": window,
            "scale": meta["scale"],
            "window": d0["window"],
            "prefix_fractions": [f for _, f in TIERS],
            "method": "multistart",
            "climate": climate,
            "n_params": len(names),
            "network_class": None,
            "n_weights": len(names),
            "theta_names": names,
            "epochs": None, "lr": None,
            "seed": meta["seed"],
            "max_solver_steps": meta["max_solver_steps"],
            "cap_patience": None,
            "full_only": False,
            "target_space": "log1p_cases",
            "solver": {"method": "dopri5", "rtol": 1e-05, "atol": 1e-07},
            "c_h0": 0.01,
            "time_axis": "week0",
            "checkpoint": "best_of_starts",
            "network_output_init": None,
            "optimizer": meta["optimizer"],
            "box": meta["box"],
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "total_cases": float(np.nansum(d0["cases"])),
            "cases": [float(x) for x in d0["cases"]],
            "prefixes": prefixes,
        }
        if source == "matlab":   # which run these numbers came from
            j["source"] = "matlab"
            j["loss"] = loss
            j["cpu_model"] = M._cpu_model()
            j["git"] = M._git_state()
        os.makedirs(os.path.join(out_dir, slug), exist_ok=True)
        with open(os.path.join(out_dir, slug, "results.json"), "w") as fh:
            json.dump(j, fh)
        n += 1
        if verbose:
            print(f"  {slug:34s} T={j['window']['n_weeks']:>2d}  cal_mse "
                  + " ".join(f"{p['cal_mse']:.5f}" for p in prefixes), flush=True)
    return n, out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["plain", "climate", "both"], default="both")
    ap.add_argument("--source", choices=["python", "matlab"], default="python",
                    help="which multistart run to express (matlab is the baseline of record)")
    ap.add_argument("--loss", choices=M.LOSSES, default=M.DEFAULT_LOSS,
                    help="--source matlab: which loss's run (sets the default --ms-dir and --out-root)")
    ap.add_argument("--ms-dir", default=None, help="--source matlab: folder of ms_*.mat")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--partial", action="store_true",
                    help="--source matlab: also write windows whose run is unfinished")
    a = ap.parse_args()
    a.ms_dir = a.ms_dir or matlab_ms_dir(a.loss)
    a.out_root = a.out_root or os.path.join("results", "fits", a.loss, "multistart")
    for model in (["plain", "climate"] if a.model == "both" else [a.model]):
        print(f"=== {model} ({a.source})")
        n, out = convert(model, source=a.source, ms_dir=a.ms_dir,
                         out_root=a.out_root, partial=a.partial, loss=a.loss)
        print(f"wrote {n} results.json under {out}")


if __name__ == "__main__":
    main()
