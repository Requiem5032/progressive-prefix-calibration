"""Multistart least squares, Lizarralde-Bejarano 2020 style, in Python.

Their procedure (Lizarralde-Bejarano et al. 2020):
MATLAB lsqcurvefit, <= 4000 model evaluations per run, Latin-hypercube sampling of the
*starting* parameter values to avoid local minima, 1000 estimation tasks, estimates within
1 % of the best fit retained. Python equivalent: scipy.optimize.least_squares (trf, bounded)
from `--starts` LHS starts, one process per core.

Fitted in LOG space (theta = exp(z)), matching the networks' exp() output in main.py, so positivity is automatic and the bounds are
multiplicative. Residuals are pred_inc[:t] - log1p(cases)[:t], the same quantity main.py's
nn.MSELoss averages, so the reported MSE is directly comparable to results.json cal_mse.

Reuses main.load_window / main.prefix_weather and the existing integrators -- no repo code
is touched.

    python -m scripts.multistart_lhs --model plain --workers 4 --out ms_plain.json

The defaults are the published baseline: --bounds lizarralde --widen 1 --widen-band 100,
100 starts, seed 42, --max-nfev 2000, --max-steps 2000.

Run from the repository root as a module (-m) so that cwd is on sys.path: the script imports main and
src.* by relative path.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.stats import qmc

import main as M
from src.odecore import functions_m3 as _F3
from src.odecore.functions_m3 import integrate_m3_batched, StepCapExceeded
from src.odecore.functions_m3_climate import integrate_m3_climate_batched

# Scale-free rate bounds from Lizarralde's own ranges file (ranges.csv:
# theta_M, theta_H, beta_M, beta_H, gamma). Their human/mosquito compartment bounds are in
# Bello, Colombia population units (H_s_0 [244402, 321734]) and do not transfer to this
# log1p(cases) target, and Lambda / mu_m are absent from the file -- so every scale-dependent
# parameter instead gets a multiplicative band around main.py's literature starting values
# (SCALE_BAND), the same reference point the NUTS prior was centred on.
LIZARRALDE_BOUNDS = {
    "theta_m": (0.58, 0.88),   # theta_M
    "theta_h": (0.70, 1.75),   # theta_H
    "beta_m": (1e-3, 4.0),     # beta_M [0,4]; lower clipped off 0 for the log parameterization
    "beta_h": (1e-3, 4.0),     # beta_H [0,4]
    "gamma_h": (0.50, 1.75),   # gamma
    # mu_m from their own Range7.mat, not from data/configs/ranges.csv, which omits it
    #. Scale-free per-capita mortality, so it transfers to this target
    # unchanged; the earlier run that gave mu_m a SCALE_BAND instead was an error, and its
    # best vector pinned mu_m at 0.00196, ~80x below their published floor. lambda is in
    # Range7.mat too ([1881, 42694]) but does NOT transfer: raw mosquito recruitment at
    # Bello's population scale, meaningless against log1p(cases) at national scale.
    "mu_m": (0.16, 0.20),      # mu_M
}
SCALE_BAND = 100.0  # start / 100 .. start * 100 for ICs, Lambda and the climate params

# Climate-model rates with no Lizarralde interval. They get a
# NARROW band around main.py's start instead of SCALE_BAND * widen_band, because their
# starts are numerically-vetted stability points, not literature values, and the wide band
# is known-harmful: c_M starts at 0.01, so a x10^4 band tops out at 100, and
# functions_m3_climate.py:56-74 records that c_M = 1.0 already gives mu_m ~ 118/week at
# MEX's 17.2 C (c_M = 100 gives ~11,664/week) -- pathologically stiff under dopri5, so those
# solves would just abort against --max-steps. Symmetrically a_Lambda / r_Lambda at 100 give
# a*d^2 ~ 24,600 at cooler locations, past the ~88 float32 underflow threshold that comment
# describes, making Lambda identically 0. Note mu_m itself does NOT exist in the climate
# model -- it is replaced by mu_m(T) = c_M*(T-28)^2 + d_M -- so the published mu_m interval
# cannot transfer and only 5 of the 6 published intervals apply here.
CLIMATE_FREE_RATES = ("Lambda_base", "s_Lambda", "c_M", "a_Lambda", "r_Lambda")
CLIMATE_BAND = 10.0  # start / 10 .. start * 10 for CLIMATE_FREE_RATES


def bounds_lizarralde(names, init, widen=1.0, widen_band=100.0, climate_band=CLIMATE_BAND):
    """Faithful box: Lizarralde's published interval where one exists, else a multiplicative
    band around main.py's literature starting values.

    `widen` divides/multiplies the published intervals; the baseline uses 1 (their
    intervals as published).

    `widen_band` multiplies the SCALE_BAND around the 7 ICs and Lambda, which have no
    transferable published interval (the ICs are in this project's normalised units); the
    baseline uses 100, i.e. start / 10^4 .. start * 10^4."""
    lo, hi = [], []
    for name, v in zip(names, np.asarray(init, dtype=float)):
        if name in LIZARRALDE_BOUNDS:
            a, b = LIZARRALDE_BOUNDS[name]
            a, b = a / widen, b * widen
        elif name in CLIMATE_FREE_RATES:
            a, b = v / climate_band, v * climate_band
        else:
            a, b = v / (SCALE_BAND * widen_band), v * SCALE_BAND * widen_band
        lo.append(a)
        hi.append(b)
    return np.array(lo), np.array(hi)



_CTX = {}

def _init(model, iso, admin1, window, scale, frac, max_steps,
          fit_to_prefix=False, search_rtol=0.0, tol=1e-10):
    """Per-worker setup: load the window once, pin the target and weather."""
    torch.set_num_threads(1)
    climate = model == "climate"
    d = M.load_window(iso, admin1, window, climate=climate, scale=scale)
    y = np.log1p(d["cases"])
    T = len(y)
    t = max(M.MIN_PREFIX, int(round(frac * T)))
    names = M.M3_CLIMATE_LEARNABLE_PARAMS if climate else M.M3_LEARNABLE_PARAMS
    init = M._THETA_INIT_VALUES_CLIMATE if climate else M._THETA_INIT_VALUES_PLAIN
    ctx = {"climate": climate, "y": y, "T": T, "t": t, "names": list(names),
           "init": np.asarray(init, dtype=float), "max_steps": max_steps}
    if climate:
        ctx["temp"] = torch.as_tensor(
            M.prefix_weather(d["temperature"], d["temperature_clim"], t), dtype=torch.float32)
        ctx["rain"] = torch.as_tensor(
            M.prefix_weather(d["rainfall"], d["rainfall_clim"], t), dtype=torch.float32)
    # Opt 2: during fitting, integrate only to t -- the residual never reads weeks > t,
    # and dopri5 does not look ahead, so weeks 1..t are bit-identical (verified).
    ctx["fit_T"] = t if fit_to_prefix else T
    # Opt 1: loose rtol for the SEARCH only; the kept theta is re-evaluated at the
    # project tolerance, so the reported MSE stays comparable to results.json.
    ctx["search_rtol"] = float(search_rtol) or None
    ctx["tol"] = float(tol)
    _CTX.update(ctx)


def _pred_inc(theta, max_steps=None, upto=None):
    """Weekly incidence for one theta, over `upto` weeks (default: the whole window)."""
    T = upto or _CTX["T"]
    if _CTX["climate"]:
        cum = integrate_m3_climate_batched(theta.unsqueeze(0), _CTX["temp"], _CTX["rain"],
                                           T, max_steps=max_steps)
    else:
        cum = integrate_m3_batched(theta.unsqueeze(0), T, max_steps=max_steps)
    return torch.diff(cum.squeeze(0), prepend=torch.zeros(1))


def _residual_and_jac(z):
    """Residuals r = pred_inc[:t] - y[:t] and dr/dz, via autograd through the solver.

    One forward solve and ONE vmap-batched reverse pass (grad_outputs = I_t,
    is_grads_batched=True) instead of t separate backward passes -- the row-by-row version
    cost ~890 s per least_squares run on this window (t = 49).
    """
    t = _CTX["t"]
    zt = torch.tensor(np.asarray(z, dtype=np.float64), dtype=torch.float32, requires_grad=True)
    rtol = _CTX.get("search_rtol")
    saved = _F3.ODE_SOLVER["rtol"]
    if rtol:
        _F3.ODE_SOLVER["rtol"] = rtol
    try:
        pi = _pred_inc(torch.exp(zt), max_steps=_CTX["max_steps"],
                       upto=_CTX["fit_T"])[:t]
        r = pi - torch.as_tensor(_CTX["y"][:t], dtype=torch.float32)
        J = torch.autograd.grad(r, zt, grad_outputs=torch.eye(t), is_grads_batched=True,
                                retain_graph=False)[0]
    finally:
        _F3.ODE_SOLVER["rtol"] = saved
    return r.detach().numpy().astype(np.float64), J.detach().numpy().astype(np.float64)


def _fit_one(args):
    """One LHS start -> one bounded least-squares run. Returns a summary dict."""
    k, z0, lo, hi, max_nfev = args
    t = _CTX["t"]
    cache = {"key": None}

    def _both(z):
        """Residuals and Jacobian at z, cached by z so jac() can never return a stale J
        evaluated at a different point."""
        key = np.asarray(z, dtype=np.float64).tobytes()
        if cache["key"] == key:
            return cache["r"], cache["J"]
        try:
            r, J = _residual_and_jac(z)
            if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J))):
                raise FloatingPointError("non-finite residual or Jacobian")
        except (StepCapExceeded, RuntimeError, AssertionError, FloatingPointError):
            # A start the solver cannot integrate: a large flat residual makes trf back off.
            r, J = np.full(t, 1e3), np.zeros((t, len(z)))
        cache.update(key=key, r=r, J=J)
        return r, J

    def fun(z):
        return _both(z)[0]

    def jac(z):
        return _both(z)[1]

    t0 = time.time()
    try:
        res = least_squares(fun, z0, jac=jac, bounds=(lo, hi), method="trf",
                            max_nfev=max_nfev, xtol=_CTX["tol"], ftol=_CTX["tol"],
                            gtol=_CTX["tol"])
        z, cost, nfev, njev, status = res.x, float(res.cost), int(res.nfev), int(res.njev), int(res.status)
    except Exception as exc:                       # a start that cannot be fitted at all
        return {"start": k, "ok": False, "error": repr(exc)[:200], "elapsed_s": time.time() - t0}

    # Uncapped evaluation of the kept theta over the whole window, as main.py does.
    with torch.no_grad():
        pred = _pred_inc(torch.exp(torch.as_tensor(z, dtype=torch.float32))).numpy()
    y = _CTX["y"]
    return {"start": k, "ok": True, "mse_prefix": 2.0 * cost / t,
            "mse_window": float(np.mean((pred - y) ** 2)),
            "theta": np.exp(z).tolist(), "nfev": nfev, "njev": njev, "status": status,
            "elapsed_s": time.time() - t0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["plain", "climate"], default="plain")
    p.add_argument("--starts", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--frac", type=float, default=1.0, help="prefix as a fraction of the window")
    p.add_argument("--max-nfev", type=int, default=2000, help="per-run cap on residual evaluations")
    p.add_argument("--max-steps", type=int, default=2000, help="per-solve dopri5 step cap")
    p.add_argument("--iso", default=None)
    p.add_argument("--admin1", default=None)
    p.add_argument("--window", default=None)
    p.add_argument("--scale", default=None)
    p.add_argument("--bounds", choices=["lizarralde"], default="lizarralde",
                   help="lizarralde: their published intervals")
    p.add_argument("--widen", type=float, default=1.0,
                   help="with --bounds lizarralde: divide/multiply the published intervals")
    p.add_argument("--climate-band", type=float, default=CLIMATE_BAND,
                   help="with --bounds lizarralde --model climate: band for the 5 climate "
                        "rates with no published interval (Lambda_base, s_Lambda, c_M, "
                        "a_Lambda, r_Lambda); start/B..start*B. Default 10 keeps c_M and "
                        "a_Lambda/r_Lambda out of the stiff and underflow zones")
    p.add_argument("--widen-band", type=float, default=100.0,
                   help="with --bounds lizarralde: also widen the SCALE_BAND parameters "
                        "(7 ICs and Lambda) by this factor")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--search-rtol", type=float, default=0.0,
                   help="loose dopri5 rtol during the search (0 = project default 1e-5); "
                        "the kept theta is always re-evaluated at the project tolerance")
    p.add_argument("--fit-to-prefix", action="store_true",
                   help="during fitting integrate only to t instead of the whole window "
                        "(exact: weeks 1..t are bit-identical)")
    p.add_argument("--limit", type=int, default=0,
                   help="generate the LHS for --starts but run only the first LIMIT of them "
                        "(the design depends on N, so this reproduces a prefix of a larger run)")
    p.add_argument("--tol", type=float, default=1e-10,
                   help="least_squares xtol/ftol/gtol")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    iso, admin1, window, scale = M.TEST_WINDOW
    iso = a.iso or iso
    admin1 = a.admin1 or admin1
    window = a.window or window
    scale = a.scale or scale

    climate = a.model == "climate"
    names = list(M.M3_CLIMATE_LEARNABLE_PARAMS if climate else M.M3_LEARNABLE_PARAMS)
    init = np.asarray(M._THETA_INIT_VALUES_CLIMATE if climate else M._THETA_INIT_VALUES_PLAIN,
                      dtype=float)
    lo, hi = bounds_lizarralde(names, init, a.widen, a.widen_band, a.climate_band)
    zlo, zhi = np.log(lo), np.log(hi)

    # Latin hypercube over the log-space box -- Lizarralde's "LHS of initial parameter values".
    lhs = qmc.LatinHypercube(d=len(names), seed=a.seed).random(a.starts)
    z0s = zlo + lhs * (zhi - zlo)

    d = M.load_window(iso, admin1, window, climate=climate, scale=scale)
    T = len(d["cases"])
    t = max(M.MIN_PREFIX, int(round(a.frac * T)))
    print(f"multistart {a.model}: {iso}/{admin1}/{window}  T={T}  prefix t={t}  "
          f"{len(names)} params  {a.starts} LHS starts, max_nfev {a.max_nfev}, {a.workers} workers",
          flush=True)
    print(f"opts: search_rtol {a.search_rtol or 1e-5:g}  fit_to_prefix {a.fit_to_prefix}  "
          f"ls_tol {a.tol:g}", flush=True)
    print(f"bounds mode: {a.bounds}"
          + (f" (published intervals, widened {a.widen:g}x; does NOT contain the known optimum)"
             if a.widen != 1.0 else
             " (published intervals; does NOT contain the known optimum)"),
          flush=True)
    print("bounds (natural space):", flush=True)
    for n, x, y_, v in zip(names, lo, hi, init):
        if n in LIZARRALDE_BOUNDS:
            src = f"Lizarralde/{a.widen:g}..x{a.widen:g}" if a.widen != 1.0 else "Lizarralde"
        elif n in CLIMATE_FREE_RATES:
            src = f"start/{a.climate_band:g}..start*{a.climate_band:g} (climate band)"
        else:
            _b = SCALE_BAND * a.widen_band
            src = f"start/{_b:g}..start*{_b:g}"
        inside = "" if x <= v <= y_ else "   <- start outside box"
        print(f"  {n:12s} [{x:12.5g}, {y_:12.5g}]  start {v:10.4g}   {src}{inside}", flush=True)

    n_run = min(a.limit, a.starts) if a.limit else a.starts
    if n_run != a.starts:
        print(f"running the first {n_run} of the {a.starts}-point LHS design", flush=True)
    tasks = [(k, z0s[k], zlo, zhi, a.max_nfev) for k in range(n_run)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(a.model, iso, admin1, window, scale, a.frac, a.max_steps,
                                       a.fit_to_prefix, a.search_rtol, a.tol)) as ex:
        out = []
        for i, r in enumerate(ex.map(_fit_one, tasks, chunksize=1), 1):
            out.append(r)
            if i % max(1, n_run // 20) == 0 or i == n_run:
                best = min((q["mse_window"] for q in out if q.get("ok")), default=float("nan"))
                print(f"  {i}/{n_run} done, {time.time()-t0:.0f}s, best window MSE {best:.5f}",
                      flush=True)
    elapsed = time.time() - t0

    ok = [q for q in out if q.get("ok")]
    if not ok:
        errs = {}
        for q in out:
            errs[q.get("error", "?")] = errs.get(q.get("error", "?"), 0) + 1
        print(f"\nALL {n_run} RUNS FAILED. Distinct errors:")
        for e, n in sorted(errs.items(), key=lambda kv: -kv[1]):
            print(f"  {n:5d} x  {e}")
        json.dump({"model": a.model, "starts": n_run, "ok": 0, "runs": out}, open(a.out, "w"))
        sys.exit(1)
    mse = np.array([q["mse_window"] for q in ok])
    order = np.argsort(mse)
    best = float(mse[order[0]])
    within1 = int(np.sum(mse <= best * 1.01))      # Lizarralde's retention filter
    summary = {
        "model": a.model, "window": [iso, admin1, window], "T": T, "t": t,
        "bounds_mode": a.bounds, "widen": a.widen, "widen_band": a.widen_band,
        "bounds_source_fits": 0,  # published-interval box: not derived from any fit
        "starts": a.starts, "ok": len(ok), "failed": a.starts - len(ok),
        "max_nfev": a.max_nfev, "max_steps": a.max_steps, "seed": a.seed,
        "elapsed_s": elapsed, "cpu_s": float(sum(q["elapsed_s"] for q in out)),
        "workers": a.workers, "names": names,
        "bounds_lo": lo.tolist(), "bounds_hi": hi.tolist(),
        "lizarralde_bounded": [n for n in names if n in LIZARRALDE_BOUNDS],
        "scale_band": SCALE_BAND,
        "best_mse_window": best,
        "best_mse_prefix": float(ok[order[0]]["mse_prefix"]),
        "best_theta": ok[order[0]]["theta"],
        "within_1pct_of_best": within1,
        "mse_quantiles": {q: float(np.quantile(mse, q)) for q in (0, 0.01, 0.05, 0.25, 0.5, 0.75, 1.0)},
        "median_nfev": float(np.median([q["nfev"] for q in ok])),
        "median_run_s": float(np.median([q["elapsed_s"] for q in ok])),
        "runs": out,
    }
    json.dump(summary, open(a.out, "w"))
    print(f"\n{len(ok)}/{a.starts} runs converged, {elapsed:.0f}s wall, "
          f"{summary['cpu_s']:.0f}s CPU, median {summary['median_run_s']:.2f}s/run "
          f"(median nfev {summary['median_nfev']:.0f})")
    print(f"best window MSE {best:.5f}; {within1} starts within 1 % of it "
          f"({100*within1/len(ok):.1f} %)")
    print("MSE quantiles:", {k: round(v, 5) for k, v in summary["mse_quantiles"].items()})
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
