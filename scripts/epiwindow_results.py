"""Numbers and figures for the epidemic-window experiment.

Reads results/fits/transform-the-response/{method}/{plain,climate}/*/results.json
(5 methods x 2 model variants x 20 epidemic windows x 4 prefixes = 800 fits; hand-set windows,
log1p(cases) target, exp network output, climatology weather after the prefix). Every number comes
from the evaluation integration saved in results.json (pred, full_mse); no fit is rerun.

Errors (mean squared error on y = log(1 + cases)):
  observed  -- weeks 1..t, the weeks the fit was given (recomputed from pred; the saved cal_mse is the
               best training loss, which for the GRU and Transformer is taken with dropout on)
  remaining -- weeks t+1..T, the weeks the fit never saw (none at the whole window)
  window    -- weeks 1..T (full_mse)

Writes results/analysis/epiwindow/transform-the-response/report.md, window_errors.csv and summary.csv (see write_csvs)
and, with --figures, PNGs to
results/figures/{window_fits,error_distribution,climate_vs_plain,error_vs_cost,motivating_example}/all_methods*.

Run from the repository root:  python -m scripts.epiwindow_results [--figures] [--loss transform-both-sides]
"""
import argparse
import sys
import glob
import json
import math
import os
import statistics as st
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

RESULTS = "results"
# Which loss's fits to report (main.LOSSES; set by --loss): reads results/fits/{LOSS}/ and writes
# results/analysis/epiwindow/{LOSS}/; transform-both-sides figures go under
# results/figures/{family}/transform-both-sides/ so they do not overwrite the paper's.
LOSSES = ("transform-the-response", "transform-both-sides")
LOSS = LOSSES[0]
OUT = os.path.join(RESULTS, "analysis", "epiwindow", LOSS)


def set_loss(loss):
    global LOSS, OUT
    if loss not in LOSSES:
        raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES}")
    LOSS, OUT = loss, os.path.join(RESULTS, "analysis", "epiwindow", loss)
# The five methods of the paper: the multistart least-squares baseline and the four
# networks. BASE is the non-network baseline, so METHODS[1:] is "the networks" throughout.
METHODS = ["multistart", "cnn", "gru", "transformer", "fnn"]
BASE = METHODS[0]
SHORT = {"multistart": "MS", "cnn": "CNN", "gru": "GRU", "transformer": "Transformer", "fnn": "FNN"}
# The baseline has no epoch loop (scripts/multistart_to_results.py writes one record per prefix
# from the MATLAB run), so the report's per-epoch blocks skip any method whose records carry no
# loss history -- see has_epochs().
FRACS = ["1/2", "2/3", "5/6", "1"]
PCT = ["50 %", "67 %", "83 %", "100 %"]
NAMES = {("ARG", "NATIONAL"): "Argentina", ("HND", "NATIONAL"): "Honduras", ("MYS", "NATIONAL"): "Malaysia",
         ("LAO", "NATIONAL"): "Laos", ("SGP", "NATIONAL"): "Singapore", ("BRA", "SAO PAULO"): "São Paulo",
         ("PER", "PIURA"): "Piura", ("NIC", "MANAGUA"): "Managua", ("COL", "VALLE"): "Valle del Cauca",
         ("MEX", "SAN LUIS POTOSI"): "San Luis Potosí"}
ORDER = list(NAMES)


def max_lag_corr(x, y, max_lag=12):
    """Largest-magnitude correlation between x and y shifted by 0..max_lag weeks (y lagging x)."""
    best = 0.0
    for lag in range(0, max_lag + 1):
        a, b = x[: len(x) - lag], y[lag:]
        if np.std(a) > 0 and np.std(b) > 0:
            r = np.corrcoef(a, b)[0, 1]
            best = r if abs(r) > abs(best) else best
    return best


def perm_spearman(x, y, n=10000, seed=0):
    """Spearman's rho of x and y with a two-sided permutation p-value over n shuffles of y."""
    rho = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    hits = sum(abs(spearmanr(x, rng.permutation(y)).statistic) >= abs(rho) for _ in range(n))
    return rho, (hits + 1) / (n + 1)


def results_dir(method, climate):
    return os.path.join(RESULTS, "fits", LOSS, method, "climate" if climate else "plain")


def label(j):
    """'Managua 2019-20': location and the calendar years the window spans."""
    y0, y1 = j["window"]["onset"][:4], j["window"]["end"][:4]
    years = y0 if y0 == y1 else f"{y0}--{y1[2:]}"
    return f"{NAMES[(j['iso'], j['admin1'])]} {years}"


def load_all():
    """{(method, climate, window_dir): results.json}"""
    runs = {}
    for m in METHODS:
        for c in (False, True):
            for f in sorted(glob.glob(os.path.join(results_dir(m, c), "*", "results.json"))):
                with open(f) as fh:
                    runs[(m, c, f.split(os.sep)[-2])] = json.load(fh)
    return runs


def windows(runs):
    """Window folders in table order: national then regional, by location, then onset."""
    ws = {w for (_, _, w) in runs}
    key = lambda w: (ORDER.index((runs[(BASE, False, w)]["iso"], runs[(BASE, False, w)]["admin1"])), w)
    return sorted(ws, key=key)


def errors(p):
    """observed, remaining, window error of one prefix result; NaN for a failed evaluation."""
    if p["pred"] is None or not np.isfinite(p["full_mse"]):
        return math.nan, math.nan, math.nan
    pred, y, t = np.asarray(p["pred"]), np.asarray(p["target"]), p["prefix"]
    obs = float(np.mean((pred[:t] - y[:t]) ** 2))
    rem = float(np.mean((pred[t:] - y[t:]) ** 2)) if t < len(y) else math.nan
    return obs, rem, float(p["full_mse"])


def table(runs):
    """{(method, climate, window, k): (observed, remaining, window)}, k = prefix rank 0..3."""
    return {(m, c, w, k): errors(p) for (m, c, w), j in runs.items() for k, p in enumerate(j["prefixes"])}


def med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return st.median(xs) if xs else math.nan


def ranks(E, ws):
    """{(method, climate, k, i): mean rank (1 = lowest error) of the method among the five on the same model,
    over the windows, for prefix rank k and error i (0 observed, 1 remaining, 2 window); ties share the mean rank."""
    from scipy.stats import rankdata
    out = {}
    for c in (False, True):
        for k in range(4):
            for i in range(3):
                rs = [rankdata([E[(m, c, w, k)][i] for m in METHODS]) for w in ws
                      if not any(math.isnan(E[(m, c, w, k)][i]) for m in METHODS)]
                for m, r in zip(METHODS, np.mean(rs, axis=0) if rs else [math.nan] * len(METHODS)):
                    out[(m, c, k, i)] = float(r)
    return out


def weather_of(runs, c, w):
    """The window's weekly temperature and rainfall. Weather is a property of the window, not of
    the calibrator, so take it from whichever method's record stores it -- the multistart baseline's
    records are written from the MATLAB run and carry no weather."""
    for m in METHODS:
        j = runs[(m, c, w)]
        if "temperature" in j:
            return np.asarray(j["temperature"]), np.asarray(j["rainfall"])
    raise KeyError(f"no weather stored for {'climate' if c else 'plain'} {w}")


def has_epochs(runs, m, c, ws):
    """True when this method's records carry a per-epoch training history. False for the multistart
    baseline, whose fits are MATLAB trust-region runs with no epoch loop, so the report's
    per-epoch blocks (capped/stopped epochs, best epoch, solver step counts) do not apply."""
    return all(runs[(m, c, w)]["prefixes"][0].get("loss_hist") is not None for w in ws)


def evals(runs, m, c, ws):
    """Mean evaluations of the model's equations per window (training forward solves, four prefixes), millions.

    NaN when the method stores no per-epoch solver history (multistart: scipy's TRF loop counts
    residual evaluations, not RHS evaluations, so there is no comparable number to plot)."""
    hist = [runs[(m, c, w)]["prefixes"][0].get("solver_nfe_hist_shared") for w in ws]
    if any(h is None for h in hist):
        return math.nan
    return float(np.mean([sum(x for x in h if x is not None) for h in hist]) / 1e6)


def theta_of(j, k):
    return dict(zip(j["theta_names"], j["prefixes"][k]["theta"]))


def report(runs):
    E = table(runs)
    ws = windows(runs)
    out = ["# Epidemic-window results", "",
           f"Fits: {len(E)}; failed (non-finite or > 100x the largest observed value): "
           f"{sum(math.isnan(v[2]) for v in E.values())}", ""]

    # Medians: observed / remaining / window
    out += ["## Median errors over 20 windows", "", "| Model | Method | " + " | ".join(
        f"{f} obs | {f} rem | {f} win" for f in FRACS) + " |", "|---|---|" + "---|" * 12]
    for c in (False, True):
        for m in METHODS:
            cells = []
            for k in range(4):
                for i in range(3):
                    cells.append(f"{med([E[(m, c, w, k)][i] for w in ws]):.3f}")
            out.append(f"| {'climate' if c else 'plain'} | {SHORT[m]} | " + " | ".join(cells) + " |")

    # Means and maxima of the window error (blow-ups)
    out += ["", "## Window error: mean and max over 20 windows", "", "| Model | Method | " +
            " | ".join(f"{f} mean | {f} max" for f in FRACS) + " |", "|---|---|" + "---|" * 8]
    for c in (False, True):
        for m in METHODS:
            cells = []
            for k in range(4):
                v = [E[(m, c, w, k)][2] for w in ws]
                imax = int(np.nanargmax(v))
                cells += [f"{np.nanmean(v):.3f}", f"{max(v):.2f} ({label(runs[(m, c, ws[imax])])})"]
            out.append(f"| {'climate' if c else 'plain'} | {SHORT[m]} | " + " | ".join(cells) + " |")

    # Beats the baseline, best of five, below 0.1
    out += ["", "## Window error: networks vs the baseline (same model)", "",
            "Beats the baseline per prefix | best of five per prefix | windows < 0.1 per prefix", ""]
    for c in (False, True):
        best = Counter()
        for w in ws:
            for k in range(4):
                best[(min(METHODS, key=lambda m: E[(m, c, w, k)][2]), k)] += 1
        for m in METHODS:
            beats = [sum(E[(m, c, w, k)][2] < E[(BASE, c, w, k)][2] for w in ws) for k in range(4)]
            low = [sum(E[(m, c, w, k)][2] < 0.1 for w in ws) for k in range(4)]
            out.append(f"- {'climate' if c else 'plain'} {SHORT[m]}: beats {beats}, best {[best[(m, k)] for k in range(4)]}, "
                       f"<0.1 {low}")
    # Best over both models
    best = Counter()
    for w in ws:
        for k in range(4):
            mm, cc = min(((m, c) for m in METHODS for c in (False, True)), key=lambda mc: E[(mc[0], mc[1], w, k)][2])
            best[(SHORT[mm] + (" clim" if cc else ""), k)] += 1
    out += ["", "Best of all ten (method x model) per prefix: " +
            "; ".join(f"{n}: {[best[(n, k)] for k in range(4)]}" for n in sorted({n for n, _ in best}))]
    # Baseline: improvement from prefix to prefix
    out += ["", "## Remaining-week error ratio network/baseline, and window ratios", ""]
    for c in (False, True):
        for m in METHODS[1:]:
            r = [med([E[(m, c, w, k)][1] / E[(BASE, c, w, k)][1] for w in ws]) for k in range(3)]
            out.append(f"- {'climate' if c else 'plain'} {SHORT[m]} median remaining ratio (network/{SHORT[BASE]}) at 1/2, 2/3, 5/6: "
                       + ", ".join(f"{x:.2f}" for x in r))

    # Training: step limit, stopped fits, CNN breakdown
    out += ["", "## Training", ""]
    for c in (False, True):
        for m in METHODS:
            if not has_epochs(runs, m, c, ws):
                out.append(f"- {'climate' if c else 'plain'} {SHORT[m]}: no epoch loop (MATLAB trust-region fits)")
                continue
            stopped = [(label(runs[(m, c, w)]), FRACS[k]) for w in ws for k, p in enumerate(runs[(m, c, w)]["prefixes"])
                       if p.get("stopped_epoch") is not None]
            capped = sum(p.get("n_capped_epochs") or 0 for w in ws for p in runs[(m, c, w)]["prefixes"])
            early = sum(p["best_epoch"] < 50 for w in ws for p in runs[(m, c, w)]["prefixes"])
            late = sum(p["best_epoch"] >= 900 for w in ws for p in runs[(m, c, w)]["prefixes"])
            maxsteps = max(max(x for x in runs[(m, c, w)]["prefixes"][0]["solver_steps_hist_shared"] if x is not None)
                           for w in ws)
            out.append(f"- {'climate' if c else 'plain'} {SHORT[m]}: stopped {len(stopped)} {stopped}; capped epochs {capped}; "
                       f"best epoch <50: {early}/80; best epoch >=900: {late}/80; max steps of one epoch's solve {maxsteps}")
    # Observed error at the whole window vs the baseline
    out += ["", "## Parameters (whole window)", ""]
    for n in ["Lambda_base", "c_M"]:
        for m in METHODS:
            v = [theta_of(runs[(m, True, w)], -1)[n] for w in ws]
            out.append(f"- climate {n} {SHORT[m]}: <1e-3 in {sum(x < 1e-3 for x in v)}/20, "
                       f"median {med(v):.3g}, min {min(v):.2g}, max {max(v):.2g}")

    # Average rank among the five methods on the same model
    R = ranks(E, ws)
    out += ["", "## Average rank over 20 windows (1 = lowest error among the five methods, same model)", "",
            "| Model | Method | " + " | ".join(f"{f} obs | {f} rem | {f} win" for f in FRACS) + " |",
            "|---|---|" + "---|" * 12]
    for c in (False, True):
        for m in METHODS:
            out.append(f"| {'climate' if c else 'plain'} | {SHORT[m]} | " + " | ".join(
                f"{R[(m, c, k, i)]:.2f}" for k in range(4) for i in range(3)) + " |")

    # Cost
    out += ["", "## Cost (per window, all four prefixes together)", "",
            "| Method | Evals plain (M) | Evals climate (M) | Time plain (h) | Time climate (h) | Run plain (h) | Run climate (h) |",
            "|---|---|---|---|---|---|---|"]
    def window_seconds(m, c, w):
        """Wall seconds for one window, all four prefixes. A network trains its four prefixes in one
        batched run, so every prefix records that run's time and prefix 0 holds it. The multistart
        baseline runs each window x prefix as its own MATLAB job, so its four times are summed."""
        P = runs[(m, c, w)]["prefixes"]
        if has_epochs(runs, m, c, [w]):
            return P[0]["elapsed_seconds_shared"]
        return sum(p["elapsed_seconds_shared"] for p in P)

    for m in METHODS:
        row = []
        for what in ("nfe", "time"):
            for c in (False, True):
                if what == "nfe" and not has_epochs(runs, m, c, ws):
                    row.append("--")      # no epoch loop, so no comparable evaluation count
                    continue
                v = []
                for w in ws:
                    p = runs[(m, c, w)]["prefixes"][0]
                    v.append(sum(x for x in p["solver_nfe_hist_shared"] if x is not None) / 1e6 if what == "nfe"
                             else window_seconds(m, c, w) / 3600)
                row.append(f"{np.mean(v):.2f}")
        for c in (False, True):
            if not has_epochs(runs, m, c, ws):
                # Multistart: created_utc is when multistart_to_results converted the run, not when it
                # finished. run_allwindows.m runs the window x prefix jobs one after another, each on
                # all workers, so start to finish is the sum of their wall times.
                row.append(f"{sum(window_seconds(m, c, w) for w in ws) / 3600:.1f}")
                continue
            ends = [np.datetime64(runs[(m, c, w)]["created_utc"][:19]) for w in ws]
            starts = [e - np.timedelta64(int(window_seconds(m, c, w)), "s") for e, w in zip(ends, ws)]
            row.append(f"{(max(ends) - min(starts)) / np.timedelta64(1, 'h'):.1f}")
        out.append(f"| {SHORT[m]} | " + " | ".join(row) + " |")

    # Climate vs plain
    out += ["", "## Climate-forced vs plain (window error)", ""]
    for m in METHODS:
        cells = []
        for k in range(4):
            r = [E[(m, True, w, k)][2] / E[(m, False, w, k)][2] for w in ws]
            cells.append(f"{FRACS[k]}: lower {sum(x < 1 for x in r)}, higher {sum(x > 1 for x in r)}, "
                         f"median ratio {med(r):.3f}")
        out.append(f"- {SHORT[m]}: " + "; ".join(cells))
    out += ["", f"{SHORT[BASE]} window error per window, plain -> climate, by ratio:", ""]
    for k in range(4):
        rows = sorted((E[(BASE, True, w, k)][2] / E[(BASE, False, w, k)][2],
                       label(runs[(BASE, False, w)]), E[(BASE, False, w, k)][2],
                       E[(BASE, True, w, k)][2]) for w in ws)
        out.append(f"- {FRACS[k]}: " + "; ".join(f"{n} {p:.3f}->{c:.3f}" for _, n, p, c in rows))
    out += ["", f"{SHORT[BASE]} remaining-week error, climate vs plain:", ""]
    for k in range(3):
        r = [E[(BASE, True, w, k)][1] / E[(BASE, False, w, k)][1] for w in ws]
        out.append(f"- {FRACS[k]}: lower {sum(x < 1 for x in r)}, higher {sum(x > 1 for x in r)}, "
                   f"median ratio {med(r):.3f}")

    # Descriptors (baseline)
    for k in (0, 3):
        out += ["", f"## Climate benefit vs descriptors ({SHORT[BASE]}, prefix {FRACS[k]}, window error)", "",
                "| Descriptor | rho (20 windows) | p | rho (10 locations) | p |", "|---|---|---|---|---|"]
        rows = []
        for w in ws:
            j = runs[(BASE, True, w)]
            y = np.asarray(j["prefixes"][-1]["target"])
            T, R = weather_of(runs, True, w)
            rows.append(dict(loc=(j["iso"], j["admin1"]),
                             logr=math.log(E[(BASE, True, w, k)][2] / E[(BASE, False, w, k)][2]),
                             plain=E[(BASE, False, w, k)][2], peak_week=int(y.argmax()) + 1,
                             length=len(y), T_mean=T.mean(), T_range=T.max() - T.min(),
                             dT27=abs(T.mean() - 27), R_mean=R.mean(), R_range=R.max() - R.min(),
                             corr_T=max_lag_corr(T, y), corr_R=max_lag_corr(R, y)))
        logr = np.array([r["logr"] for r in rows])
        locs = {}
        for r in rows:
            locs.setdefault(r["loc"], []).append(r)
        for d in ["plain", "peak_week", "length", "T_mean", "T_range", "dT27", "R_mean", "R_range", "corr_T", "corr_R"]:
            rho, pv = perm_spearman(np.array([r[d] for r in rows], dtype=float), logr)
            x = np.array([np.mean([r[d] for r in v]) for v in locs.values()], dtype=float)
            rho2, pv2 = perm_spearman(x, np.array([np.mean([r["logr"] for r in v]) for v in locs.values()]))
            out.append(f"| {d} | {rho:+.2f} | {pv:.3f} | {rho2:+.2f} | {pv2:.3f} |")
        if k == 3:
            out += ["", "Per-window descriptors (whole window): " + "; ".join(
                f"{label(runs[(BASE, True, w)])}: T_range {r['T_range']:.1f}, T_mean {r['T_mean']:.1f}, "
                f"ratio {math.exp(r['logr']):.2f}" for w, r in zip(ws, rows))]

    # Per-window breakdown
    out += ["", "## Per window (window error)", "",
            "| Window | weeks | peak wk | MS 1/2 | MS 2/3 | MS 5/6 | MS 1 | best net 1/2 | best net 1 | MS clim 1/2 | MS clim 1 | best net clim 1 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in ws:
        j = runs[(BASE, False, w)]
        y = j["prefixes"][-1]["target"]
        lsq = [E[(BASE, False, w, k)][2] for k in range(4)]
        bn = lambda c, k: min(METHODS[1:], key=lambda m: E[(m, c, w, k)][2])
        cell = lambda c, k: f"{E[(bn(c, k), c, w, k)][2]:.2f} {SHORT[bn(c, k)]}"
        out.append(f"| {label(j)} | {len(y)} | {int(np.argmax(y)) + 1} | " + " | ".join(f"{x:.2f}" for x in lsq) +
                   f" | {cell(False, 0)} | {cell(False, 3)} | {E[(BASE, True, w, 0)][2]:.2f} | "
                   f"{E[(BASE, True, w, 3)][2]:.2f} | {cell(True, 3)} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--loss", choices=LOSSES, default=LOSSES[0],
                    help="whose fits to report (default transform-the-response, the paper's)")
    args = ap.parse_args()
    set_loss(args.loss)
    runs = load_all()
    if len(runs) != 200:  # the report compares every network with the multistart baseline
        have = {m: sum(1 for (mm, _, _) in runs if mm == m) for m in METHODS}
        sys.exit(f"results/fits/{LOSS}/ holds {len(runs)} of the 200 results.json the report needs "
                 f"(20 windows x plain/climate x {', '.join(METHODS)}); found {have}")
    os.makedirs(OUT, exist_ok=True)
    text = report(runs)
    with open(os.path.join(OUT, "report.md"), "w") as fh:
        fh.write(text + "\n")
    print(text)
    for path in write_csvs(runs):
        print(path)
    if args.figures:
        for path in figures(runs):
            print(path)



# ── Figures ───────────────────────────────────────────────────────

def figures(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    FRAC_TITLES = ["50 % of the window", "67 %", "83 %", "100 %"]
    from scripts.figstyle import (BAR_FITTED, BAR_UNFITTED, DPI, INK, KFMT, LABELS, METHOD_STYLE,
                                  MUTED, STYLE, TEXT_WIDTH, figure_path, merged_legend,
                                  setup_fonts, tidy)

    setup_fonts()
    E = table(runs)
    ws = windows(runs)
    by_name = {w: w for w in ws}
    written = []

    suffix = ""

    def save(fig, rel):
        """Draw to results/figures/{rel}; for a non-default loss, results/figures/{family}/{LOSS}/{rest}."""
        if LOSS != LOSSES[0]:
            family, _, rest = rel.partition("/")
            rel = f"{family}/{LOSS}/{rest}"
        if suffix:
            stem, ext = os.path.splitext(rel)
            rel = stem + suffix + ext
        path = figure_path(*rel.split("/"))
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        written.append(path)

    def panel(ax, j, k, curves, ymax):
        """One prefix of one window: observed bars (dark = fitted) and the fitted curves, in weekly cases."""
        y = np.expm1(j["prefixes"][k]["target"])  # plotted in weekly cases
        t, wk = j["prefixes"][k]["prefix"], np.arange(1, len(y) + 1)
        ax.bar(wk[:t], y[:t], width=0.85, color=BAR_FITTED, label="Weeks fitted")
        ax.bar(wk[t:], y[t:], width=0.85, color=BAR_UNFITTED, label="Weeks not fitted")
        for name, jj, style in curves:
            ax.plot(wk, np.minimum(np.expm1(jj["prefixes"][k]["pred"]), ymax * 1.05), label=name, **style)
        ax.set_ylim(0, ymax)
        ax.set_xlim(0.5, len(y) + 0.5)
        ax.set_title(FRAC_TITLES[k], fontsize=7.5)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(KFMT)
        tidy(ax)

    blue = dict(color="#2a78d6", lw=1.3)
    dark = dict(color=INK, lw=1.0, ls=(0, (3, 1.5)))
    # Every epidemic at every prefix, all five methods overlaid: one full-page figure per model and resolution
    method_style = METHOD_STYLE  # scripts/figstyle.py, shared with every other figure
    for c in (False, True):
        for scale, rows in (("national", ws[:10]), ("regional", ws[10:])):
            fig, axes = plt.subplots(len(rows), 4, figsize=(TEXT_WIDTH, 8.3))
            for r, w in enumerate(rows):
                j0 = runs[(BASE, c, w)]
                cases = np.expm1(j0["prefixes"][-1]["target"])
                ymax = float(cases.max()) * 1.3
                wk = np.arange(1, len(cases) + 1)
                for k in range(4):
                    ax = axes[r][k]
                    t = j0["prefixes"][k]["prefix"]
                    ax.bar(wk[:t], cases[:t], width=0.9, color=BAR_FITTED, label="Weeks fitted")
                    ax.bar(wk[t:], cases[t:], width=0.9, color=BAR_UNFITTED, label="Weeks not fitted")
                    for m in METHODS:
                        pred = np.expm1(runs[(m, c, w)]["prefixes"][k]["pred"])
                        ax.plot(wk, np.minimum(pred, ymax * 1.05), label=LABELS[m], **method_style[m])
                    ax.set_ylim(0, ymax)
                    ax.set_xlim(0.5, len(cases) + 0.5)
                    ax.yaxis.set_major_locator(MaxNLocator(2))
                    ax.yaxis.set_major_formatter(KFMT)
                    ax.tick_params(labelsize=5.2, length=1.5, pad=1)
                    if k:
                        ax.set_yticklabels([])
                    if r == 0:
                        ax.set_title(PCT[k], fontsize=7)
                    ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))  # rows differ in length
                    tidy(ax)
                axes[r][0].set_ylabel(label(j0).replace("Valle del Cauca", "Valle").replace("--", "–"),
                                      fontsize=5.8, rotation=0, ha="right", va="center", labelpad=4)
            for ax in axes[-1]:
                ax.set_xlabel("Week", fontsize=6)
            merged_legend(fig, axes.ravel(), [LABELS[m] for m in METHODS] + ["Weeks fitted", "Weeks not fitted"],
                          loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0), fontsize=6.3)
            fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.35, w_pad=0.3)
            save(fig, f"window_fits/all_methods/{'climate' if c else 'plain'}_{scale}.png")

    # Error of every fit, one panel per prefix
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 2.6), sharey=True)
    for k, ax in enumerate(axes):
        for i, m in enumerate(METHODS):
            for c in (False, True):
                v = [E[(m, c, w, k)][2] for w in ws]
                x = i + (0.18 if c else -0.18)
                s = STYLE[c]
                ax.scatter([x] * len(v), v, s=8, marker=s["marker"], facecolors="none", edgecolors=s["color"],
                           linewidths=0.6, zorder=2, label=s["label"].capitalize() if (i == 0 and k == 0) else None)
                ax.hlines(med(v), x - 0.15, x + 0.15, color=INK, linewidth=1.4, zorder=3)
        ax.set_yscale("log")
        ax.set_xticks(range(len(METHODS)), [LABELS[m] for m in METHODS], rotation=45, ha="right")
        ax.set_title(PCT[k])
        ax.grid(True, axis="y", alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
        tidy(ax)
    axes[0].set_ylabel("Window error (log scale)")  # equals the calibration error at 100 %
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color=INK, lw=1.4)], l + ["Median"], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.4)
    save(fig, "error_distribution/all_methods.png")

    # Climate-forced against plain, multistart baseline, at f = 1/2 and f = 1
    kinds = {"lower": dict(color="#2a78d6", marker="o", label="Climate-forced lower"),
             "higher": dict(color="#c0504d", marker="^", label="Climate-forced higher")}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, TEXT_WIDTH * 0.5))
    for ax, k in zip(axes, (0, 3)):
        pts = [(E[(BASE, False, w, k)][2], E[(BASE, True, w, k)][2], w) for w in ws]
        lo = min(min(p, c) for p, c, _ in pts) / 1.5
        hi = max(max(p, c) for p, c, _ in pts) * 1.5
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, ls="--", zorder=1, label="Equal error")
        for p, c, w in pts:
            kk = kinds["lower" if c < p else "higher"]
            ax.scatter(p, c, s=16, color=kk["color"], marker=kk["marker"], zorder=3, edgecolors="white", linewidths=0.5)
        for kk in kinds.values():
            ax.scatter([], [], s=16, color=kk["color"], marker=kk["marker"], label=kk["label"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(PCT[k])
        ax.set_xlabel("Plain model: Window error")  # equals the calibration error at 100 %
        ax.set_ylabel("Climate-forced model: Window error")
        tidy(ax)
    merged_legend(fig, axes, [k["label"] for k in kinds.values()] + ["Equal error"], loc="upper center", ncol=3,
                  bbox_to_anchor=(0.5, 1.0), fontsize=6.3)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "climate_vs_plain/all_methods.png")

    # Motivating example: Malaysia 2016-17 and Managua 2019-20, multistart baseline and the FNN
    # Accuracy against cost: median window error against equation evaluations, one panel per prefix
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.2), sharex=True)
    axes = axes.ravel()
    for k, ax in enumerate(axes):
        for c in (False, True):
            s = STYLE[c]
            for m in METHODS:
                x, y = evals(runs, m, c, ws), med([E[(m, c, w, k)][2] for w in ws])
                if not math.isfinite(x):
                    continue  # multistart: no comparable equation-evaluation count (see evals)
                ax.scatter(x, y, s=18, marker=s["marker"], color=s["color"], edgecolors="white", linewidths=0.5,
                           zorder=3, label=s["label"].capitalize() if (m == BASE and k == 0) else None)
                nudge = {("cnn", False, 2): (3, -8)}.get((m, c, k), (3, 2))  # the baseline and CNN overlap at 83 %
                ax.annotate(SHORT[m] if m != "transformer" else "T", (x, y), xytext=nudge,
                            textcoords="offset points", fontsize=5.5, color=s["color"])
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1.0], ["0.25", "0.5", "1"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(PCT[k])
        ax.grid(True, alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
        tidy(ax)
    for ax in axes[::2]:
        ax.set_ylabel("Median window error")
    for ax in axes[2:]:
        ax.set_xlabel("Evaluations (millions)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.8, h_pad=0.8)
    save(fig, "error_vs_cost/all_methods.png")

    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.3), sharey="row")
    for row, w in zip(axes, ["MYS_NATIONAL_2016-11-14", "NIC_MANAGUA_2019-02-04"]):
        curves = [(LABELS[BASE], runs[(BASE, False, w)], blue), ("FNN", runs[("fnn", False, w)], dark)]
        ymax = float(np.expm1(max(curves[0][1]["prefixes"][-1]["target"]))) * 1.25
        for k, ax in enumerate(row):
            panel(ax, curves[0][1], k, curves, ymax)
        row[0].set_ylabel(f"{label(curves[0][1])}\nWeekly cases")
    for ax in axes[1]:
        ax.set_xlabel("Week")
    merged_legend(fig, axes.ravel(), [LABELS[BASE], "FNN", "Weeks fitted", "Weeks not fitted"], loc="upper center",
                  ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6, w_pad=0.5)
    save(fig, "motivating_example/all_methods.png")

    return written



def write_csvs(runs):
    """Two CSVs in results/analysis/epiwindow/transform-the-response/:

    window_errors.csv  one row per model, method, prefix and window: the observed, remaining and
                       window error of that fit.
    summary.csv        one row per model, method and prefix: the median of each error over the 20
                       windows, the windows in which the method beats the multistart baseline
                       (empty for the baseline itself), the windows in which it has the lowest window
                       error of the five, and its average rank by window error (1 = lowest; ties
                       share the mean rank).

    Returns the two paths."""
    import csv
    E = table(runs)
    ws = windows(runs)
    R = ranks(E, ws)
    model = lambda c: "climate" if c else "plain"
    num = lambda x: "" if math.isnan(x) else repr(x)

    errors_path = os.path.join(OUT, "window_errors.csv")
    with open(errors_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model", "method", "prefix_fraction", "prefix_weeks", "window", "label",
                     "observed_error", "remaining_error", "window_error"])
        for c in (False, True):
            for m in METHODS:
                for k, f in enumerate(FRACS):
                    for w in ws:
                        j = runs[(m, c, w)]
                        wr.writerow([model(c), m, f, j["prefixes"][k]["prefix"], w, label(j),
                                     *map(num, E[(m, c, w, k)])])

    summary_path = os.path.join(OUT, "summary.csv")
    with open(summary_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["model", "method", "prefix_fraction", "median_observed_error",
                     "median_remaining_error", "median_window_error", "windows_beating_baseline",
                     "windows_lowest_of_five", "average_rank"])
        for c in (False, True):
            for m in METHODS:
                for k, f in enumerate(FRACS):
                    beats = "" if m == BASE else sum(E[(m, c, w, k)][2] < E[(BASE, c, w, k)][2] for w in ws)
                    lowest = sum(min(METHODS, key=lambda n: E[(n, c, w, k)][2]) == m for w in ws)
                    wr.writerow([model(c), m, f, *(num(med([E[(m, c, w, k)][i] for w in ws])) for i in range(3)),
                                 beats, lowest, num(R[(m, c, k, 2)])])
    return errors_path, summary_path


if __name__ == "__main__":
    main()
