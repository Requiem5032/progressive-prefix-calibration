"""Python (torchdiffeq + scipy) vs MATLAB (ode45 + lsqcurvefit) on one window.

Two stages, each per model (plain / climate), reading the files the MATLAB side wrote:

  solver      the same parameter vectors (bench_{model}.mat: theta_test) solved by
              torchdiffeq dopri5 in float32 (what every fit uses) and float64, against
              matlab/bench_solver.m's ode45 (float64). Per vector: MSE vs log1p(cases),
              max relative difference of the weekly incidence on signal-carrying weeks
              (|inc| > 1e-3 max), RHS evaluations, median wall time of 3 solves, one thread.
  multistart  scripts/multistart_lhs.py's output (ms_python_{model}.json) against
              matlab/bench_multistart.m's (ms_matlab_{model}.mat), same 100 LHS starts and
              box. Per start: window MSE, seconds, function evaluations; MATLAB's fitted
              theta re-evaluated in torchdiffeq float32 and float64, so a best-MSE gap can
              be split into solver/precision and optimizer.

Writes results/analysis/python_vs_matlab/transform-the-response/{solver,multistart}_{model}.csv and
summary_{solver,multistart}.csv (one row per model, rewritten for the models present).

    python -m scripts.compare_python_matlab --stage solver --model plain climate
    python -m scripts.compare_python_matlab --stage multistart --model plain climate
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from scipy.io import loadmat

from src.odecore.functions_m3 import integrate_m3_batched
from src.odecore.functions_m3_climate import integrate_m3_climate_batched

DIR = "results/analysis/python_vs_matlab/transform-the-response"


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None


def _mat(path):
    return loadmat(path, squeeze_me=True)


def _solver(D, dtype):
    T = int(D["T"])
    if str(D["model"]) == "climate":
        temp = torch.as_tensor(np.asarray(D["temp"], float), dtype=dtype)
        rain = torch.as_tensor(np.asarray(D["rain"], float), dtype=dtype)
        return lambda th, stats=None: integrate_m3_climate_batched(th, temp, rain, T, stats=stats)
    return lambda th, stats=None: integrate_m3_batched(th, T, stats=stats)


def py_solve(D, theta, dtype, nrep=0):
    """(weekly incidence float64, nfe, median seconds of nrep timed solves or None)."""
    f = _solver(D, dtype)
    th = torch.as_tensor(np.asarray(theta, float), dtype=dtype).reshape(1, -1)
    stats = {}
    with torch.no_grad():
        cum = f(th, stats)
        secs = None
        if nrep:
            tt = []
            for _ in range(nrep):
                t0 = time.perf_counter(); f(th); tt.append(time.perf_counter() - t0)
            secs = float(np.median(tt))
    inc = torch.diff(cum[0], prepend=torch.zeros(1, dtype=dtype)).numpy().astype(np.float64)
    return inc, int(stats["nfe"]), secs


def rel_signal(a, ref):
    big = np.abs(ref) > 1e-3 * np.max(np.abs(ref))
    return float(np.max(np.abs(a[big] - ref[big]) / np.abs(ref[big])))


def _write(path, rows):
    with open(path, "w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))  # union, first-seen order
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader(); w.writerows(rows)


def _update_summary(path, rows):
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    keep = [r for r in old if r["model"] not in {x["model"] for x in rows}]
    _write(path, sorted(keep + rows, key=lambda r: r["model"]))


def stage_solver(model, nrep):
    D = _mat(f"{DIR}/bench_{model}.mat")
    ML = _mat(f"{DIR}/solver_matlab_{model}.mat")
    y = np.asarray(D["y"], float)
    labels = [str(s) for s in np.atleast_1d(D["test_labels"])]
    TH = np.asarray(D["theta_test"], float)
    _solver(D, torch.float32)(torch.as_tensor(TH[:1], dtype=torch.float32))  # warm-up
    rows = []
    for k, (lab, th) in enumerate(zip(labels, TH)):
        inc32, nfe32, s32 = py_solve(D, th, torch.float32, nrep)
        inc64, nfe64, _ = py_solve(D, th, torch.float64)
        ok = bool(np.atleast_1d(ML["ok"])[k])
        incm = np.asarray(ML["inc"], float)[k] if ok else np.full_like(inc64, np.nan)
        rows.append({
            "label": lab,
            "mse_matlab_ode45_f64": float(np.mean((incm - y) ** 2)),
            "mse_python_f32": float(np.mean((inc32 - y) ** 2)),
            "mse_python_f64": float(np.mean((inc64 - y) ** 2)),
            "maxrel_matlab_vs_python_f64": rel_signal(incm, inc64) if ok else None,
            "maxrel_python_f32_vs_f64": rel_signal(inc32, inc64),
            "nfe_matlab": int(np.atleast_1d(ML["nfe"])[k]) if ok else None,
            "nfe_python_f32": nfe32, "nfe_python_f64": nfe64,
            "secs_matlab": float(np.atleast_1d(ML["secs"])[k]) if ok else None,
            "secs_python_f32": s32,
        })
        if (k + 1) % 20 == 0:
            print(f"  {model}: {k + 1}/{len(TH)}", flush=True)
    _write(f"{DIR}/solver_{model}.csv", rows)

    def med(key):
        return float(np.nanmedian([np.nan if r[key] is None else r[key] for r in rows]))
    by = {r["label"]: r for r in rows}
    s = {
        "model": model, "n_vectors": len(rows), "cpu_model": _cpu_model(),
        "median_secs_matlab": med("secs_matlab"), "median_secs_python_f32": med("secs_python_f32"),
        "speedup_matlab": med("secs_python_f32") / med("secs_matlab"),
        "median_nfe_matlab": med("nfe_matlab"), "median_nfe_python_f32": med("nfe_python_f32"),
        "median_secs_per_rhs_matlab": float(np.nanmedian([r["secs_matlab"] / r["nfe_matlab"] for r in rows if r["nfe_matlab"]])),
        "median_secs_per_rhs_python_f32": float(np.median([r["secs_python_f32"] / r["nfe_python_f32"] for r in rows])),
        "median_maxrel_matlab_vs_python_f64": med("maxrel_matlab_vs_python_f64"),
        "max_maxrel_matlab_vs_python_f64": float(np.nanmax([np.nan if r["maxrel_matlab_vs_python_f64"] is None else r["maxrel_matlab_vs_python_f64"] for r in rows])),
        "median_maxrel_python_f32_vs_f64": med("maxrel_python_f32_vs_f64"),
        "best_fit_mse_matlab": by.get("python_best", {}).get("mse_matlab_ode45_f64"),
        "best_fit_mse_python_f32": by.get("python_best", {}).get("mse_python_f32"),
        "best_fit_mse_python_f64": by.get("python_best", {}).get("mse_python_f64"),
        "matlab_failed": int(sum(1 for r in rows if r["nfe_matlab"] is None)),
    }
    _update_summary(f"{DIR}/summary_solver.csv", [s])
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})


def stage_multistart(model, tag=""):
    D = _mat(f"{DIR}/bench_{model}.mat")
    ML = _mat(f"{DIR}/ms_matlab_{model}{tag}.mat")
    P = json.load(open(f"{DIR}/ms_python_{model}.json"))
    y = np.asarray(D["y"], float)
    runs = {r["start"]: r for r in P["runs"]}
    n = int(ML["nstarts"])
    rows = []
    for k in range(n):
        pr = runs.get(k, {})
        mse_m = float(np.atleast_1d(ML["mse"])[k])
        th_m = np.asarray(ML["thetas"], float)[k]
        ok_m = np.isfinite(mse_m)
        rows.append({
            "start": k,
            "mse_python": pr.get("mse_window") if pr.get("ok") else None,
            "mse_matlab": mse_m if ok_m else None,
            "mse_matlab_theta_in_python_f32": float(np.mean((py_solve(D, th_m, torch.float32)[0] - y) ** 2)) if ok_m else None,
            "mse_matlab_theta_in_python_f64": float(np.mean((py_solve(D, th_m, torch.float64)[0] - y) ** 2)) if ok_m else None,
            "secs_python": pr.get("elapsed_s"),
            "secs_matlab": float(np.atleast_1d(ML["secs"])[k]),
            "nfev_python": pr.get("nfev"), "njev_python": pr.get("njev"),
            "funccount_matlab": int(np.atleast_1d(ML["nfev"])[k]) if ok_m else None,
            "iterations_matlab": int(np.atleast_1d(ML["iters"])[k]) if ok_m else None,
            "exitflag_matlab": int(np.atleast_1d(ML["flag"])[k]) if ok_m else None,
        })
    _write(f"{DIR}/multistart_{model}{tag}.csv", rows)

    def col(key):
        return np.array([np.nan if r[key] is None else r[key] for r in rows], float)
    mp, mm = col("mse_python"), col("mse_matlab")
    kp, km = int(np.nanargmin(mp)), int(np.nanargmin(mm))
    th_p = np.asarray(runs[kp]["theta"], float)
    best_p64 = float(np.mean((py_solve(D, th_p, torch.float64)[0] - y) ** 2))
    best_m64 = rows[km]["mse_matlab_theta_in_python_f64"]
    names = [str(s) for s in np.atleast_1d(D["names"])]
    th_m = np.asarray(ML["thetas"], float)[km]
    s = {
        "model": model, "starts": n, "cpu_model": _cpu_model(),
        "matlab_fd_step": float(ML["fdstep"]) if "fdstep" in ML else float(np.sqrt(np.finfo(float).eps)),
        "converged_python": int(np.isfinite(mp).sum()), "converged_matlab": int(np.isfinite(mm).sum()),
        "wall_s_python": P["elapsed_s"], "wall_s_matlab": float(ML["wall"]),
        "workers_python": P["workers"], "workers_matlab": int(ML["nworkers"]),
        "sum_secs_python": float(np.nansum(col("secs_python"))), "sum_secs_matlab": float(np.nansum(col("secs_matlab"))),
        "median_secs_per_start_python": float(np.nanmedian(col("secs_python"))),
        "median_secs_per_start_matlab": float(np.nanmedian(col("secs_matlab"))),
        "speedup_matlab_sum_secs": float(np.nansum(col("secs_python")) / np.nansum(col("secs_matlab"))),
        "median_nfev_python": float(np.nanmedian(col("nfev_python"))),
        "median_funccount_matlab": float(np.nanmedian(col("funccount_matlab"))),
        "median_iterations_matlab": float(np.nanmedian(col("iterations_matlab"))),
        "best_mse_python": float(mp[kp]), "best_start_python": kp,
        "best_mse_matlab": float(mm[km]), "best_start_matlab": km,
        "best_mse_python_theta_f64": best_p64, "best_mse_matlab_theta_f64": best_m64,
        "best_gap_pct_same_solver_f64": (best_m64 - best_p64) / best_p64 * 100,
        "median_mse_python": float(np.nanmedian(mp)), "median_mse_matlab": float(np.nanmedian(mm)),
        "within_1pct_python": int(np.sum(mp <= mp[kp] * 1.01)), "within_1pct_matlab": int(np.sum(mm <= mm[km] * 1.01)),
        "python_better_starts": int(np.sum(mp < mm)),
        "median_abs_rel_ode45_vs_torch_f64_pct": float(np.nanmedian(np.abs(col("mse_matlab_theta_in_python_f64") - mm) / mm) * 100),
        "best_theta_python": json.dumps(dict(zip(names, np.round(th_p, 6).tolist()))),
        "best_theta_matlab": json.dumps(dict(zip(names, np.round(th_m, 6).tolist()))),
    }
    _update_summary(f"{DIR}/summary_multistart{tag}.csv", [s])
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["solver", "multistart"], required=True)
    ap.add_argument("--model", nargs="+", choices=["plain", "climate"], default=["plain", "climate"])
    ap.add_argument("--nrep", type=int, default=3, help="timed repeats per solve (solver stage)")
    ap.add_argument("--matlab-tag", default="",
                    help="multistart: read ms_matlab_{model}{TAG}.mat, write multistart_{model}{TAG}.csv "
                         "and summary_multistart{TAG}.csv (e.g. _fd1e-4, the FD-step test)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    for m in a.model:
        stage_solver(m, a.nrep) if a.stage == "solver" else stage_multistart(m, a.matlab_tag)


if __name__ == "__main__":
    main()
