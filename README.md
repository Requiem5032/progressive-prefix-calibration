# Progressive-prefix calibration of a dengue SEIR model

Code and fitted results for the paper *Progressive-prefix calibration of a dengue SEIR
model: neural calibrators with and without climate forcing*.

Each of 20 epidemic windows at ten locations is calibrated from scratch on its first
50 %, 67 %, 83 % and 100 %, by five methods — a multistart least-squares baseline and four
neural calibrators (CNN, GRU, Transformer, FNN) at a matched budget of 5,500–6,000
weights — on a plain (14-parameter) and a climate-forced (17-parameter) version of the
adult-only vector–host model of Lizarralde-Bejarano et al.

## Layout

```
main.py                 the experiment: one window x four prefixes x one method
src/odecore/            the two model versions (plain, climate-forced)
src/mlcore/             the four neural calibrators
src/utils/, src/config/ shared helpers and constants
scripts/                data pipeline, window selection, MATLAB bridge, analysis, figures
matlab/                 the multistart least-squares baseline (lsqcurvefit + ode45)
results/fits/transform-the-response/
                        200 results.json: the fits the paper reports (loss MSE(ODE output, log1p(cases)))
results/fits/transform-both-sides/
                        fits with loss MSE(log1p(ODE output), log1p(cases)), written by
                        `python main.py --loss transform-both-sides ...`; empty so far
results/analysis/       the generated report and CSV tables; analyses that depend on the loss
                        (epiwindow/, multistart/, python_vs_matlab/, network_rerun_2026-11-05/)
                        each have a transform-the-response/ and an empty transform-both-sides/ subfolder
environment.yaml        conda environment
```

## Environment

```bash
conda env create -f environment.yaml
conda activate ode
```

Anaconda's terms for `repo.anaconda.com` must be accepted before the environment solves;
that is a legal agreement and has to be done by the person installing.

Scripts under `scripts/` run as modules from this directory:

```bash
python -m scripts.epiwindow_results     # correct
python scripts/epiwindow_results.py     # fails: cannot see src/
```

`main.py` runs directly (`python main.py --method cnn --all`).

## Reproducing the paper

The fitted results are included, so the tables and figures regenerate without refitting:

```bash
python -m scripts.epiwindow_results   # report.md, window_errors.csv, summary.csv
python -m scripts.make_figures               # every figure, into results/figures/
```

Run against the included `results/fits/transform-the-response/`, these reproduce the numbers the paper reports.

To refit instead (about 10 h for the networks on four cores, about 36 h for the MATLAB
multistart):

```bash
python main.py --method cnn --all --workers 4            # and gru, transformer, fnn
python main.py --method cnn --climate --all --workers 4
python -m scripts.export_matlab_allwindows               # writes the MATLAB inputs
(cd matlab && matlab -batch "run_allwindows('../results/analysis/python_vs_matlab/transform-the-response/allwindows', 4, '../results/analysis/python_vs_matlab/transform-the-response/allwindows_rtol1e-8_central', 1e-4, 1e-8, 'central')")
python -m scripts.summarize_matlab_allwindows --ms-dir results/analysis/python_vs_matlab/transform-the-response/allwindows_rtol1e-8_central
python -m scripts.multistart_to_results --source matlab  # -> results/fits/transform-the-response/multistart/
```

## Data

The surveillance and weather inputs are not redistributed. Rebuild them with:

```bash
python -m scripts.extract_opendengue          # OpenDengue weekly records
python -m scripts.geocode_opendengue_admin1
python -m scripts.fetch_meteorology_history   # Open-Meteo historical archive
python -m scripts.build_epidemic_windows      # -> data/opendengue/windows_epidemic/
```

Sources: OpenDengue (https://opendengue.org) and Open-Meteo
(https://open-meteo.com), under their own licences.

The 20 windows themselves were set by hand from the endemic-channel plots of each
location's full record and are hard-coded as `MANUAL_WINDOWS` in
`scripts/select_epidemic_windows.py`, so they do not depend on re-running the selection.
