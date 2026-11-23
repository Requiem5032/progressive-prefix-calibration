"""Regenerate every figure in the project, from one command, in one style.

Adding a figure means adding it to FIGURES below -- not writing another plotting script with
its own palette, its own save helper and its own idea of the resolution. Everything shared
(palette, type sizes, per-method colours, tidy(), merged_legend(), save(), DPI, TEXT_WIDTH)
comes from scripts/figstyle.py; scripts/figure_io.py owns where files land.

    python -m scripts.make_figures --list        # families, their inputs, and what they draw
    python -m scripts.make_figures               # every family whose inputs are present
    python -m scripts.make_figures epiwindow     # one or more families
    python -m scripts.make_figures --check       # input availability only, draw nothing
    python -m scripts.make_figures --publish     # 600 dpi

Figures are DRAFT quality (120 dpi) by default, because that is what you want while looking
at them. --publish renders at 600 dpi; it is several times slower.

Each family runs as its own `python -m scripts.<module>` subprocess. That keeps one family's
matplotlib state, module-level constants and failures out of the others, and means the
command reproduces exactly what running that script by hand would produce. A family whose
inputs are missing is skipped with a reason; a family that fails is reported and the rest
still run, with a non-zero exit at the end.

Run from the repository root.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

# name -> (argv after "python -m", glob/path that must exist, description)
FIGURES = {
    "epiwindow": (
        ["scripts.epiwindow_results", "--figures"],
        "results/fits/transform-the-response/multistart/plain/*/results.json",
        "window fits, error distribution, climate vs plain, error vs cost, "
        "motivating example -- the multistart baseline and the four networks"),
    "multistart": (
        ["scripts.plot_multistart"],
        "results/analysis/multistart/transform-the-response/pubrates_allwindows/*.json",
        "the two multistart diagnostics with no analogue elsewhere: parameter spread in the "
        "retained set, and fitted rates against the published intervals"),
    "endemic_channel": (
        ["scripts.plot_endemic_channel"],
        "results/analysis/endemic_channel_corpus",
        "endemic channel and epidemic windows"),
    "loss_history": (
        ["scripts.plot_loss_history"],
        "results/fits/transform-the-response",
        "per-run training loss curves"),
}


def available(needs):
    return bool(glob.glob(needs)) if any(c in needs for c in "*?[") else os.path.exists(needs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("families", nargs="*", choices=sorted(FIGURES), default=[],
                    help="families to draw (default: all whose inputs are present)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true", help="report inputs, draw nothing")
    ap.add_argument("--quiet", action="store_true", help="only the per-family summary lines")
    ap.add_argument("--publish", action="store_true",
                    help="render at 600 dpi (default: 120 dpi draft)")
    a = ap.parse_args()

    from scripts.figure_io import DRAFT_DPI, PUBLISH_DPI
    env = {**os.environ, "FIG_DPI": str(PUBLISH_DPI if a.publish else DRAFT_DPI)}

    if not os.path.isdir("scripts") or not os.path.isdir("results"):
        sys.exit("run from the repository root: python -m scripts.make_figures")

    if a.list or a.check:
        for name, (argv, needs, doc) in FIGURES.items():
            print(f"{'ok     ' if available(needs) else 'MISSING'} {name:16s} {doc}")
            print(f"{'':24s} python -m {' '.join(argv)}")
            print(f"{'':24s} needs {needs}")
        return

    names = a.families or [n for n, (_, needs, _) in FIGURES.items() if available(needs)]
    failed, skipped, t_all = [], [], time.time()
    for name in names:
        argv, needs, _ = FIGURES[name]
        if not available(needs):
            print(f"-- {name}: SKIPPED, missing {needs}")
            skipped.append(name)
            continue
        print(f"-- {name}: python -m {' '.join(argv)}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", *argv], capture_output=True, text=True, env=env)
        lines = [ln.strip() for ln in r.stdout.splitlines()
                 if ln.strip().startswith("results/figures")]
        if not a.quiet:
            for ln in lines:
                print(f"   {ln}")
        if r.returncode:
            failed.append(name)
            print(f"   FAILED rc={r.returncode}")
            print("   " + "\n   ".join((r.stderr or "").strip().splitlines()[-6:]))
        else:
            print(f"   {len(lines)} figures in {time.time() - t0:.0f}s")

    dpi = env["FIG_DPI"]
    print(f"\n{len(names) - len(failed) - len(skipped)}/{len(names)} families in "
          f"{time.time() - t_all:.0f}s at {dpi} dpi "
          f"({'publication' if a.publish else 'draft; --publish for 600 dpi'})")
    if skipped:
        print("skipped (no inputs): " + ", ".join(skipped))
    if failed:
        print("FAILED: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
