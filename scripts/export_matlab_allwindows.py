"""Export every window x prefix x model for the MATLAB multistart.

For each of the 20 epidemic windows (main.LOCATIONS_EPIDEMIC_WINDOWS), the four prefixes
(main.PREFIX_FRACTIONS) and both models, runs scripts.export_for_matlab with the settings
of the Python multistart sweep (results/analysis/multistart/transform-the-response/pubrates_allwindows{,_climate}/:
--bounds lizarralde --widen 1 --widen-band 100, 100 LHS starts, seed 42), so MATLAB
optimizes the same starts in the same box. The sweep's JSON for that window/prefix is the
--ref-json (its best theta is the port-agreement check point in bench_multistart.m).

Writes results/analysis/python_vs_matlab/{loss}/allwindows/bench_{model}_{ISO}_{ADMIN1}_{window}_{f050|f067|f083|full}.mat;
then run matlab/run_allwindows.m on that folder.

    python -m scripts.export_matlab_allwindows [--skip-existing] [--loss transform-both-sides]

--loss transform-both-sides (2026-11-20): the .mat files carry the loss, and the upper edge of the
box for the 7 ICs (and the plain model's Lambda) is start x 1e8 instead of x 1e4 (TBS_IC_HI). On
the case scale the human population bounds the weekly incidence, and start x 1e4 caps it at ~4e4,
below the total cases of 11 of the 20 windows. The Python reference JSON is only the port-agreement
check point of bench_multistart.m, so the transform-the-response sweep serves for both losses.
"""
import argparse
import os
import subprocess
import sys

import main as M

OUT = "results/analysis/python_vs_matlab/transform-the-response/allwindows"
TBS_IC_HI = 1e8


def out_dir(loss=M.DEFAULT_LOSS):
    return f"results/analysis/python_vs_matlab/{loss}/allwindows"
SRC = {"plain": "results/analysis/multistart/transform-the-response/pubrates_allwindows",
       "climate": "results/analysis/multistart/transform-the-response/pubrates_allwindows_climate"}
FTAG = {1 / 2: "f050", 2 / 3: "f067", 5 / 6: "f083", 1: "full"}


def ref_json(model, iso, admin1, window, ftag):
    stem = f"ms_{model}_pubrates_band100_100_{iso}_{admin1.replace(' ', '-')}_{window}"
    if ftag != "full":
        return f"{SRC[model]}/{stem}_{ftag}.json"
    return f"{SRC[model]}/{stem}{'_full' if model == 'climate' else ''}.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--loss", choices=M.LOSSES, default=M.DEFAULT_LOSS)
    a = ap.parse_args()
    outdir = out_dir(a.loss)
    extra = ["--loss", a.loss] + (["--ic-hi", repr(TBS_IC_HI)] if a.loss == "transform-both-sides" else [])
    os.makedirs(outdir, exist_ok=True)
    jobs = 0
    for model in ("plain", "climate"):
        for iso, admin1, window, scale in M.LOCATIONS_EPIDEMIC_WINDOWS:
            for frac in M.PREFIX_FRACTIONS:
                ftag = FTAG[frac]
                tag = f"{model}_{iso}_{admin1.replace(' ', '-')}_{window}_{ftag}"
                out = f"{outdir}/bench_{tag}.mat"
                if a.skip_existing and os.path.exists(out):
                    continue
                ref = ref_json(model, iso, admin1, window, ftag)
                if not os.path.exists(ref):
                    sys.exit(f"missing Python reference {ref}")
                subprocess.run([sys.executable, "-m", "scripts.export_for_matlab",
                                "--model", model, "--bounds", "lizarralde", "--widen", "1",
                                "--widen-band", "100", "--seed", "42", "--starts", "100",
                                "--frac", repr(float(frac)), "--iso", iso, "--admin1", admin1,
                                "--window", window, "--scale", scale,
                                "--ref-json", ref, "--out", out] + extra, check=True)
                jobs += 1
    print(f"exported {jobs} files to {outdir}")


if __name__ == "__main__":
    main()
