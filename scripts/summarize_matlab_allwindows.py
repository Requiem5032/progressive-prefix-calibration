"""Summarize the MATLAB multistart over every window x prefix x model.

Reads results/analysis/python_vs_matlab/transform-the-response/allwindows/ms_<tag>.mat (matlab/run_allwindows.m,
finite-difference step 1e-4) and, for reference, the Python sweep's JSON for the same
window/prefix (scripts/export_matlab_allwindows.ref_json). A multistart is judged by its
best start, so per run: best whole-window MSE, best prefix MSE, the start that gave it,
wall and summed per-start seconds, iterations, starts that hit the iteration cap, exit
flags, starts within 1 % of the best; and the Python best and wall time.

Writes <ms-dir>/summary_allwindows.csv (one row per model/window/prefix).

    python -m scripts.summarize_matlab_allwindows
    python -m scripts.summarize_matlab_allwindows \
        --ms-dir results/analysis/python_vs_matlab/transform-the-response/allwindows_rtol1e-8_central
"""
import argparse
import csv
import glob
import json
from collections import Counter

import numpy as np
from scipy.io import loadmat

from scripts.export_matlab_allwindows import OUT, ref_json


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ms-dir", default=OUT, help="folder of ms_<tag>.mat (bench files are always in OUT)")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(f"{a.ms_dir}/ms_*.mat")):
        tag = f.split("/ms_")[1][:-4]
        model, iso, rest = tag.split("_", 2)
        admin1, window, ftag = rest.rsplit("_", 2)
        ML = loadmat(f, squeeze_me=True)
        D = loadmat(f"{OUT}/bench_{tag}.mat", squeeze_me=True)
        P = json.load(open(ref_json(model, iso, admin1.replace("-", " "), window, ftag)))
        mse = np.atleast_1d(ML["mse"]).astype(float)
        mpre = np.atleast_1d(ML["mse_prefix"]).astype(float)
        it = np.atleast_1d(ML["iters"]).astype(float)
        fl = np.atleast_1d(ML["flag"]).astype(float)
        k = int(np.nanargmin(mse)) if np.isfinite(mse).any() else -1
        flags = Counter(int(x) for x in fl[np.isfinite(fl)])
        rows.append({
            "model": model, "iso": iso, "admin1": admin1.replace("-", " "), "window": window,
            "prefix": ftag, "t": int(D["t"]), "T": int(D["T"]),
            "matlab_fd_step": float(ML["fdstep"]),
            "matlab_fd_type": str(ML["fdtype"]) if "fdtype" in ML else "forward",
            "matlab_search_rtol": float(ML["odertol"]) if "odertol" in ML else 1e-5,
            "converged_matlab": int(np.isfinite(mse).sum()),
            "best_mse_matlab": float(mse[k]) if k >= 0 else None,
            "best_mse_prefix_matlab": float(mpre[k]) if k >= 0 else None,
            "best_start_matlab": k,
            "within_1pct_matlab": int(np.sum(mse <= mse[k] * 1.01)) if k >= 0 else 0,
            "wall_s_matlab": float(ML["wall"]),
            "sum_secs_matlab": float(np.nansum(ML["secs"])),
            "median_iterations_matlab": float(np.nanmedian(it)),
            "capped_starts_matlab": int(np.sum(it >= int(ML["maxnfev"]))),
            "exitflags_matlab": json.dumps(dict(sorted(flags.items()))),
            "best_mse_python": P["best_mse_window"],
            "wall_s_python": P["elapsed_s"],
            "best_ratio_matlab_over_python": (float(mse[k]) / P["best_mse_window"]) if k >= 0 else None,
            "best_theta_matlab": json.dumps(dict(zip([str(s) for s in np.atleast_1d(D["names"])],
                                                     np.round(np.asarray(ML["thetas"], float)[k], 6).tolist())))
                                 if k >= 0 else None,
        })
    out = f"{a.ms_dir}/summary_allwindows.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    for model in ("plain", "climate"):
        r = [x for x in rows if x["model"] == model]
        if not r:
            continue
        ratio = np.array([x["best_ratio_matlab_over_python"] or np.nan for x in r], float)
        print(f"{model}: {len(r)} runs, MATLAB wall {sum(x['wall_s_matlab'] for x in r) / 3600:.2f} h; "
              f"best MSE ratio MATLAB/Python median {np.nanmedian(ratio):.3f}, "
              f"MATLAB within 1 % of Python or better {int(np.sum(ratio <= 1.01))}/{len(r)}")


if __name__ == "__main__":
    main()
