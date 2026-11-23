"""Progressive-prefix calibration of the adult-only vector--host dengue model,
with or without Abdelrazec-Gumel climate forcing.

Ten locations (five national, five regional) contribute two epidemic windows each,
20 windows of 26-70 weeks. Each window is calibrated from scratch on its first
1/2, 2/3, 5/6 and all of its weeks (PREFIX_FRACTIONS); the ODE is integrated over
the whole window at every prefix, so the weeks after the prefix are a forecast. The
fit target is log1p(weekly cases). --loss chooses how the ODE output meets it:
transform-the-response (default, the paper's fit) compares the output as it is;
transform-both-sides compares log1p of the output (see LOSSES).

Methods, selected with --method:
  cnn / gru / transformer / fnn
    A from-scratch forecaster maps the observed prefix to the parameter vector;
    AdamW backpropagates through the ODE solver into the network weights. All four
    share a budget of 5,500-6,000 weights: cnn 5,870 (src/mlcore/cnn/model.py plus the
    LayerNorm that _build_forecaster adds),
    gru 5,894 (src/mlcore/gru/model_small.py), transformer 5,882
    (src/mlcore/transformer/model_small.py), fnn 5,534 (78-week input, hidden 40).

No network sees the weather. --climate changes two things only: which integrator
runs (integrate_m3_climate_batched instead of integrate_m3_batched) and how many
parameters the head produces (17 instead of 14).

Run one window with --iso and --window <onset date> (national: omit --admin1, which
defaults to "NATIONAL"; regional: --admin1 required), all 20 with --all, or --test
for a smoke test on the hardest window. --list prints every window.
"""

import os, sys, time, json, math, subprocess, functools
from datetime import datetime, timezone
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from src.odecore.functions_m3 import (
    integrate_m3_batched, M3_LEARNABLE_PARAMS, M3_LEARNABLE_DEFAULTS, ODE_SOLVER, C_H0, StepCapExceeded,
)
from src.odecore.functions_m3_climate import (
    integrate_m3_climate_batched, M3_CLIMATE_LEARNABLE_PARAMS, M3_CLIMATE_LEARNABLE_DEFAULTS,
)
from src.mlcore import (
    CNNForecaster, GRUForecasterSmall, TransformerForecasterSmall, FNNForecaster,
)
from src.config import MLFLOW_TRACKING_URI, PHYSICAL_CORES
from src.utils.mlflow_logger import (
    log_metrics, log_params,
    set_experiment, set_tracking_uri, start_run,
)
from src.utils.epiyear import PLOT_DIVERGE_MSE_THRESHOLD, diverged

_DATA_DIR = "data/opendengue"

# Prefixes as fractions of each epidemic window: half, two thirds, five sixths and
# the whole window. Prefix length t = round(f * window length), at least MIN_PREFIX
# weeks (the CNN's two pooling steps need 4 inputs).
PREFIX_FRACTIONS = [1 / 2, 2 / 3, 5 / 6, 1]
MIN_PREFIX = 4


def prefixes_for(n_weeks):
    """Prefix lengths (weeks) of a window of n_weeks: one per PREFIX_FRACTIONS, ascending, no duplicates."""
    return sorted({max(MIN_PREFIX, int(round(f * n_weeks))) for f in PREFIX_FRACTIONS})

N_PARAMS_M3 = 14
N_PARAMS_M3_CLIMATE = len(M3_CLIMATE_LEARNABLE_PARAMS)  # 17 (7 ICs + 10 rates, incl. a_Lambda/r_Lambda )

# Literature starting values of the parameters; the derivation of each is in
# M3_LEARNABLE_DEFAULTS / M3_CLIMATE_LEARNABLE_DEFAULTS. _build_forecaster sets every
# network's output-layer bias so that its first-epoch theta equals these.
_THETA_INIT_VALUES_PLAIN = torch.tensor(
    [M3_LEARNABLE_DEFAULTS.get(name, 1.0) for name in M3_LEARNABLE_PARAMS]
)
_THETA_INIT_VALUES_CLIMATE = torch.tensor(
    [M3_CLIMATE_LEARNABLE_DEFAULTS.get(name, 1.0) for name in M3_CLIMATE_LEARNABLE_PARAMS]
)

METHODS = ["cnn", "gru", "transformer", "fnn"]
# Matched budget of ~5.9k weights per network.
_FORECASTER_CLASSES = {
    "cnn": CNNForecaster,                          # 5,870 weights with the LayerNorm _build_forecaster adds
    "gru": GRUForecasterSmall,                     # 5,894 (hidden_dim=24) -- see gru/model_small.py
    "transformer": TransformerForecasterSmall,     # 5,882 (d_model=18/nhead=2/dff=36) -- see transformer/model_small.py
    # Padded input FNN_MAX_LEN (the longest window) instead of 52 and hidden 40 instead of 48
    #: 5,534 weights plain / 5,657 climate (hidden 48 would give 7,022 / 7,169).
    "fnn": functools.partial(FNNForecaster, hidden_dim=40, max_len=78),
}
FNN_MAX_LEN = 78  # = scripts/select_epidemic_windows.MAX_WEEKS

def _build_forecaster(method, n_params, climate):
    """Build a forecaster whose first-epoch output is exactly the literature
    starting parameters, whatever its input.

    The output layer's weights are set to zero and its bias to log() of the
    starting values (_THETA_INIT_VALUES_*), so every architecture begins the fit
    from the same parameter vector and the four are comparable. The first gradient
    step makes the weights non-zero and the network learns from there. This is done
    here rather than in the model classes, which keep their own defaults.

    The output activation is exp(), replacing the classes' Softplus: Softplus is near-linear for large outputs, which on the
    log1p target leaves the GRU and FNN still descending at epoch 1000.

    The CNN additionally gets a LayerNorm on the pooled features before the output
    Linear (+64 weights). Its ReLU convolutional features are unbounded, so without
    it the first AdamW steps move log theta by a median of 10.1 over five steps and
    the ODE goes stiff; with it, 1.6.
    """
    net = _FORECASTER_CLASSES[method](output_dim=n_params)
    if method == "cnn":
        flat, lin, act = net.head
        net.head = nn.Sequential(flat, nn.LayerNorm(lin.in_features), lin, act)
    out_layers = [m for m in net.modules() if isinstance(m, nn.Linear) and m.out_features == n_params]
    assert len(out_layers) == 1, f"{method}: expected one output Linear with {n_params} outputs, found {len(out_layers)}"
    softplus = [(parent, name) for parent in net.modules()
                for name, child in parent.named_children() if isinstance(child, nn.Softplus)]
    assert len(softplus) == 1, f"{method}: expected one output Softplus, found {len(softplus)}"
    setattr(*softplus[0], _Exp())
    init = (_THETA_INIT_VALUES_CLIMATE if climate else _THETA_INIT_VALUES_PLAIN).to(torch.float32)
    with torch.no_grad():
        out_layers[0].weight.zero_()
        out_layers[0].bias.copy_(torch.log(init))
    return net


class _Exp(nn.Module):
    def forward(self, x):
        return torch.exp(x)


# (iso, admin1, year, scale) for the retired calendar-year design: 10 locations,
# two years each. scale picks the data files -- admin0 reads the national corpus,
# admin1 the regional one.
LOCATIONS_10LOCATIONS_2YEARS = [
    ("BRA", "NATIONAL",  2024, "admin0"),
    ("BRA", "NATIONAL",  2023, "admin0"),
    ("MEX", "NATIONAL",  2024, "admin0"),
    ("MEX", "NATIONAL",  2023, "admin0"),
    ("VNM", "NATIONAL",  2019, "admin0"),
    ("VNM", "NATIONAL",  2018, "admin0"),
    ("PHL", "NATIONAL",  2022, "admin0"),
    ("PHL", "NATIONAL",  2019, "admin0"),
    ("MYS", "NATIONAL",  2022, "admin0"),
    ("MYS", "NATIONAL",  2019, "admin0"),
    ("PER", "PIURA",     2023, "admin1"),
    ("PER", "PIURA",     2017, "admin1"),
    ("COL", "ATLANTICO", 2022, "admin1"),
    ("COL", "ATLANTICO", 2021, "admin1"),
    ("NIC", "MANAGUA",   2021, "admin1"),
    ("NIC", "MANAGUA",   2019, "admin1"),
    ("BOL", "PANDO",     2021, "admin1"),
    ("BOL", "PANDO",     2016, "admin1"),
    ("PAN", "PANAMA",    2021, "admin1"),
    ("PAN", "PANAMA",    2019, "admin1"),
]

# One year per location -- whichever of the two in LOCATIONS_10LOCATIONS_2YEARS
# has more total cases.
# Used by --all --highest-only. 10 entries, not 20.
LOCATIONS_10LOCATIONS_HIGHEST_YEAR = [
    ("BRA", "NATIONAL",  2024, "admin0"),
    ("MEX", "NATIONAL",  2024, "admin0"),
    ("VNM", "NATIONAL",  2019, "admin0"),
    ("PHL", "NATIONAL",  2019, "admin0"),
    ("MYS", "NATIONAL",  2019, "admin0"),
    ("PER", "PIURA",     2023, "admin1"),
    ("COL", "ATLANTICO", 2022, "admin1"),
    ("NIC", "MANAGUA",   2019, "admin1"),
    ("BOL", "PANDO",     2016, "admin1"),
    ("PAN", "PANAMA",    2019, "admin1"),
]

# (iso, admin1, window, scale) -- the 20 epidemic windows calibrated since
# 10 locations x 2 epidemics. scripts/select_epidemic_windows.py picks the
# locations with the endemic channel; each window's onset and end are set by eye from the
# case curves (MANUAL_WINDOWS there; data built by scripts/build_epidemic_windows.py).
# `window` is the onset date; windows are 26-70 weeks. National: ARG, HND, MYS, LAO, SGP;
# regional: BRA/SAO PAULO, PER/PIURA, NIC/MANAGUA, COL/VALLE, MEX/SAN LUIS POTOSI.
# The larger epidemic (by cases) of each location comes first.
LOCATIONS_EPIDEMIC_WINDOWS = [
    ("ARG", "NATIONAL",  "2023-08-21", "admin0"),
    ("ARG", "NATIONAL",  "2023-01-16", "admin0"),
    ("HND", "NATIONAL",  "2024-01-29", "admin0"),
    ("HND", "NATIONAL",  "2019-02-04", "admin0"),
    ("MYS", "NATIONAL",  "2016-11-14", "admin0"),
    ("MYS", "NATIONAL",  "2019-10-21", "admin0"),
    ("LAO", "NATIONAL",  "2018-12-17", "admin0"),
    ("LAO", "NATIONAL",  "2017-04-17", "admin0"),
    ("SGP", "NATIONAL",  "2020-03-16", "admin0"),
    ("SGP", "NATIONAL",  "2015-10-19", "admin0"),
    ("BRA", "SAO PAULO", "2023-08-28", "admin1"),
    ("BRA", "SAO PAULO", "2018-11-26", "admin1"),
    ("PER", "PIURA",     "2022-11-28", "admin1"),
    ("PER", "PIURA",     "2017-02-20", "admin1"),
    ("NIC", "MANAGUA",   "2019-02-04", "admin1"),
    ("NIC", "MANAGUA",   "2022-04-11", "admin1"),
    ("COL", "VALLE",     "2019-07-08", "admin1"),
    ("COL", "VALLE",     "2015-09-07", "admin1"),
    ("MEX", "SAN LUIS POTOSI", "2019-02-25", "admin1"),
    ("MEX", "SAN LUIS POTOSI", "2020-03-30", "admin1"),
]
# Endemic-channel windows: an earlier, program-generated set, superseded by the
# hand-set windows above and kept for the scripts that read the earlier results.
# `window` is the onset date (Monday of the channel's Q3 crossing); each runs to
# the epidemic's end, 11-73 weeks.
LOCATIONS_EPIDEMIC_WINDOWS_CHANNEL = [
    ("ARG", "NATIONAL",  "2023-03-06", "admin0"),
    ("ARG", "NATIONAL",  "2019-12-30", "admin0"),
    ("HND", "NATIONAL",  "2023-08-21", "admin0"),
    ("HND", "NATIONAL",  "2019-02-18", "admin0"),
    ("MYS", "NATIONAL",  "2018-11-05", "admin0"),
    ("MYS", "NATIONAL",  "2017-03-27", "admin0"),
    ("LAO", "NATIONAL",  "2018-12-17", "admin0"),
    ("LAO", "NATIONAL",  "2024-06-17", "admin0"),
    ("SGP", "NATIONAL",  "2019-10-21", "admin0"),
    ("SGP", "NATIONAL",  "2015-10-19", "admin0"),
    ("BRA", "SAO PAULO", "2023-07-31", "admin1"),
    ("BRA", "SAO PAULO", "2019-03-04", "admin1"),
    ("PER", "PIURA",     "2022-11-14", "admin1"),
    ("PER", "PIURA",     "2017-02-20", "admin1"),
    ("NIC", "MANAGUA",   "2019-01-28", "admin1"),
    ("NIC", "MANAGUA",   "2022-06-13", "admin1"),
    ("COL", "VALLE",     "2019-10-14", "admin1"),
    ("COL", "VALLE",     "2015-09-07", "admin1"),
    ("MEX", "MORELOS",   "2018-12-17", "admin1"),
    ("MEX", "MORELOS",   "2013-05-06", "admin1"),
]
# The larger epidemic of each location (selection.csv lists it first). Used by --all --highest-only.
LOCATIONS_EPIDEMIC_WINDOWS_HIGHEST = LOCATIONS_EPIDEMIC_WINDOWS[::2]

# --test shortcut: a 49-week multi-wave epidemic on a high year-round baseline,
# the hardest of the 20 to fit.
TEST_WINDOW = ("MYS", "NATIONAL", "2016-11-14", "admin0")

# Hardest location-year of the retired calendar-year design: 53 of its 65
# (method, prefix) fits diverged in a 50-epoch scan, the highest of any location
# (the easiest, NIC, had 0). Deliberately hard rather than representative -- a
# location every method handles cleanly would not catch a regression.
TEST_LOCATION = ("COL", "ATLANTICO", 2022, "admin1")


# ── results.json ─────────────────────────────────────
# One results.json per window directory, next to progressive.log: fitted theta,
# the prediction and target, the loss curve and the run settings, so any
# downstream quantity can be recomputed with one forward integration instead of
# a refit.

RESULTS_JSON_SCHEMA_VERSION = 10  # 10: "loss" field; transform-both-sides runs also store pred_ode_output


class _Progress:
    """Per-epoch progress for one fit, reporting only.

    - Interactive terminal: a tqdm bar on stderr, updated every epoch (stdout,
      and with it progressive.log, is untouched).
    - `path` given: a one-line progress file, overwritten every epoch, so a
      --all worker (whose stdout/stderr go to progressive.log) can be watched
      with `cat <save_dir>/progress.txt`.
    """
    def __init__(self, label, total, path=None):
        self.label, self.total, self.path = label, total, path
        self.t0 = time.perf_counter()
        self.bar = (tqdm(total=total, desc=label, file=sys.stderr, mininterval=0, dynamic_ncols=True)
                    if sys.stderr.isatty() else None)

    def update(self, ep, postfix):
        elapsed = time.perf_counter() - self.t0
        per_epoch = elapsed / (ep + 1)
        if self.bar is not None:
            self.bar.set_postfix_str(postfix, refresh=False)
            self.bar.update(1)
        if self.path:
            line = (f"{self.label}  epoch {ep + 1}/{self.total}  {postfix}  "
                    f"elapsed {elapsed:.0f}s  {per_epoch:.2f}s/epoch  eta {per_epoch * (self.total - ep - 1):.0f}s\n")
            try:
                with open(f"{self.path}.tmp", "w") as fh:
                    fh.write(line)
                os.replace(f"{self.path}.tmp", self.path)
            except OSError:
                pass

    def close(self):
        if self.bar is not None:
            self.bar.close()


def _git_state():
    """{"commit": short hash, "dirty": uncommitted changes?}; None on failure."""
    cwd = os.path.dirname(os.path.abspath(__file__))
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    commit = run("rev-parse", "--short", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _cpu_model():
    """CPU model name, e.g. "11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz"; None if unknown.
    Recorded (schema 9) because the same code and data give slightly different
    fits on different CPUs (rounding in vectorized math libraries)."""
    try:
        with open("/proc/cpuinfo") as f:  # Linux
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or None


def _to_jsonable(x):
    """Tensors/arrays -> lists, numpy scalars -> Python scalars, NaN/inf -> None
    (plain json.dump would write NaN, which is not valid JSON)."""
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        return _to_jsonable(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return _to_jsonable(x.tolist())
    if isinstance(x, np.generic):
        return _to_jsonable(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _network_info(method, n_params):
    """Network class and trainable-weight count, recorded in results.json so a
    result names the exact architecture it came from."""
    if method not in _FORECASTER_CLASSES:
        return {"network_class": None, "n_weights": None}
    with torch.random.fork_rng():  # building a network draws random weights; keep the global stream untouched
        net = _build_forecaster(method, n_params, climate=(n_params == 17))
    cls = net.__class__.__name__ + (f"(hidden_dim={net.hidden_dim})" if hasattr(net, "hidden_dim") else "")
    if method == "cnn":
        cls += "+LayerNorm"  # pooled-feature LayerNorm added in _build_forecaster
    return {"network_class": cls, "n_weights": sum(p.numel() for p in net.parameters())}


def _save_results_json(save_dir, record):
    """Atomic write: a crash never leaves a truncated results.json."""
    path = f"{save_dir}/results.json"
    with open(f"{path}.tmp", "w") as f:
        json.dump(_to_jsonable(record), f, indent=2, allow_nan=False)
    os.replace(f"{path}.tmp", path)


# The loss (names from Carroll & Ruppert 1988, Transformation and Weighting in Regression):
#   transform-the-response  MSE(ODE output, log1p(cases)) -- the paper's fit; the output is
#                           compared as it is, so the comparison sets its scale
#   transform-both-sides    MSE(log1p(ODE output), log1p(cases)) -- their model (4.5) with
#                           lambda = 0 and a shift of 1; the output stays on the case scale
# Both use the same target, log1p(cases), and the same network input, log1p(cases)[:t].
LOSSES = ("transform-the-response", "transform-both-sides")
DEFAULT_LOSS = "transform-the-response"

# results/ layout: results.json + progressive.log in
# results/fits/{loss}/{method}/{plain|climate}/{window}/, each plot in
# results/figures/{kind}/{method}/{plain|climate}/{window}.png for transform-the-response and
# results/figures/{kind}/transform-both-sides/{method}/{plain|climate}/{window}.png for the other loss.
FITS_BASE = "results/fits"
FITS_ROOT = f"{FITS_BASE}/{DEFAULT_LOSS}"
FIGURES_ROOT = "results/figures"


def _fits_root(loss):
    return f"{FITS_BASE}/{loss}"


def _default_save_dir(method, climate, loss=DEFAULT_LOSS):
    return f"{_fits_root(loss)}/{method}/{'climate' if climate else 'plain'}"


def _experiment_name(save_dir_base, method, climate, loss=DEFAULT_LOSS):
    # The default save dir keeps the MLflow experiment name of the folder it
    # replaced, so new runs join the existing history; a --save-dir names its own.
    if os.path.normpath(save_dir_base) == os.path.normpath(_default_save_dir(method, climate, loss)):
        name = f"{method}_epiwindow_manual_m3{'_climate' if climate else ''}_10locations_2epidemics"
        return name if loss == DEFAULT_LOSS else f"{name}_{loss.replace('-', '_')}"
    return os.path.basename(os.path.normpath(save_dir_base))


def _figure_path(save_dir, kind, loss=DEFAULT_LOSS):
    """results/figures/{kind}/[{loss}/]{method}/{model}/{window}.png for a window under
    the loss's fits root ({loss}/ only for a non-default loss, so transform-the-response
    figures keep their paths); a --save-dir outside it keeps {kind}.png next to results.json."""
    rel = os.path.relpath(save_dir, _fits_root(loss))
    if rel.startswith(".."):
        return f"{save_dir}/{kind}.png"
    sub = "" if loss == DEFAULT_LOSS else f"{loss}/"
    path = f"{FIGURES_ROOT}/{kind}/{sub}{rel}.png"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _in_target_space(pred_inc, loss):
    """The ODE's weekly incidence in the space it is compared with log1p(cases) in.

    transform-the-response: as it is. transform-both-sides: log1p of it, after clamping at 0 --
    solver error can leave an incidence slightly below 0, and log1p(< -1) is nan. The clamp
    passes no gradient below 0. This is the one deliberate transform of the prediction inside
    the loss (CLAUDE.md, black-box rule).
    """
    if loss == "transform-both-sides":
        return torch.log1p(pred_inc.clamp_min(0))
    if loss != "transform-the-response":
        raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES}")
    return pred_inc


# ── Data loading ─────────────────────────────────────────────────

def load_single_year(iso, admin1, year, *, climate, scale):
    """Load exactly one representative epi year (+ weather if climate)."""
    if scale == "admin0":
        meta_file = "metadata_geocoded_admin0.csv" if climate else "metadata_admin0.csv"
        npz_file = "climate_trajectories_admin0.npz" if climate else "trajectories_admin0.npz"
    else:
        meta_file = "metadata_geocoded.csv" if climate else "metadata.csv"
        npz_file = "climate_trajectories.npz" if climate else "trajectories.npz"

    meta = pd.read_csv(f"{_DATA_DIR}/{meta_file}")
    npz = np.load(f"{_DATA_DIR}/{npz_file}", allow_pickle=True)

    subset = meta[(meta["iso"] == iso) & (meta["admin1"] == admin1) & (meta["iso_year"] == year)]
    if len(subset) == 0:
        raise ValueError(f"{iso}/{admin1}/{year}: not in {meta_file}")
    idx = subset.index[0]

    out = {
        "iso": iso, "admin1": admin1, "year": year,
        "cases": np.asarray(npz["cases"][idx], dtype=np.float64),
        "norm":  np.asarray(npz["norm_inc"][idx], dtype=np.float64),
        "prior": float(npz["prior_means"][idx]),
    }
    # Same formula as scripts/extract_opendengue.py's normalize_windows() (prior_count=4.0);
    # calendar-year design only (retired).
    cases_zeroed = np.where(np.isnan(out["cases"]), 0.0, out["cases"])
    T_win = len(cases_zeroed)
    out["running_mean"] = np.maximum(
        (4.0 * out["prior"] + np.cumsum(cases_zeroed)) / (4.0 + np.arange(1, T_win + 1)), 0.01)
    if climate:
        temperature = np.asarray(npz["temperature_2m_mean"][idx], dtype=np.float64)
        rainfall = np.asarray(npz["rain_mean"][idx], dtype=np.float64)
        # A NaN anywhere in the climate series poisons every RK4 step from
        # that point on; forward-fill defensively (JPN/Tokyo/2014 needed
        # this for a single trailing week --).
        out["temperature"] = pd.Series(temperature).ffill().to_numpy()
        out["rainfall"] = pd.Series(rainfall).ffill().to_numpy()
    return out


def load_window(iso, admin1, window, *, climate, scale):
    """Load one epidemic window (+ weather if climate) from data/opendengue/windows_epidemic.

    Same keys as load_single_year, with "year" set to the window's onset date and
    "window" holding its metadata. Every window has weather, so climate only decides
    whether temperature/rainfall are returned.
    """
    meta = pd.read_csv(f"{_DATA_DIR}/windows_epidemic/metadata.csv")
    npz = np.load(f"{_DATA_DIR}/windows_epidemic/trajectories.npz", allow_pickle=True)
    subset = meta[(meta["iso"] == iso) & (meta["admin1"] == admin1) & (meta["window"] == window)]
    if len(subset) == 0:
        raise ValueError(f"{iso}/{admin1}/{window}: not in windows_epidemic/metadata.csv")
    idx = subset.index[0]
    row = subset.iloc[0]
    out = {
        "iso": iso, "admin1": admin1, "year": window, "scale": scale,
        "window": {"onset": row["onset"], "end": row["end"], "n_weeks": int(row["n_weeks"]),
                   "peak_week": int(row["peak_week"])},
        "cases": np.asarray(npz["cases"][idx], dtype=np.float64),
        "prior": float(npz["prior_means"][idx]),
    }
    # The fit target, log1p(weekly cases). The key is "norm" for historical reasons;
    # the running-mean norm_inc in the .npz is not used.
    # Windows have no missing week (scripts/select_epidemic_windows.py checks it).
    out["norm"] = np.log1p(out["cases"])
    if climate:
        out["temperature"] = np.asarray(npz["temperature_2m_mean"][idx], dtype=np.float64)
        out["rainfall"] = np.asarray(npz["rain_mean"][idx], dtype=np.float64)
        # 30-year same-ISO-week climatology (scripts/build_epidemic_windows.weekly_climatology),
        # used after each prefix's last observed week -- see prefix_weather.
        out["temperature_clim"] = np.asarray(npz["temperature_clim"][idx], dtype=np.float64)
        out["rainfall_clim"] = np.asarray(npz["rain_clim"][idx], dtype=np.float64)
    return out


def prefix_weather(observed, climatology, t):
    """The weather a prefix of t weeks is integrated with: observed for weeks 1..t,
    the 30-year same-ISO-week climatology for weeks t+1..T, so neither the fit nor
    its extrapolation sees weather from after the prefix."""
    return np.concatenate([np.asarray(observed[:t]), np.asarray(climatology[t:])])


# ── Fit / evaluate / calibrate ───────────────────────────────────

def fit_epiyear_m3_batched(norm_full, prefixes, *, method, climate, temperature=None, rainfall=None,
                           epochs=1000, lr=0.01, seed=42, progress_path=None,
                           max_steps=None, cap_patience=5, loss=DEFAULT_LOSS):
    """Fits for several prefix lengths with ONE batched ODE integration per
    epoch, for every neural forecaster. The integration
    dominates the cost and costs about the same for N=3 as for N=1, so this is
    ~2-3x faster than fitting the prefixes one after another.

    The fits stay independent, exactly as separate fits would be: each prefix has its
    own network (inputs have different lengths, so the networks are separate and
    only their outputs are stacked),
    its own AdamW, its own loss on weeks 1..t, its own skip rule and its own
    best-loss checkpoint (taken before its step). Each prefix's weights are
    initialized after torch.manual_seed(seed), as a separate fit would be, and each
    prefix keeps its own random-number state, swapped in around its forward pass,
    so dropout networks (gru*, transformer*) draw exactly the masks a separate
    fit would. The only coupling is dopri5's shared adaptive step size (the batch
    moves at the pace of its most demanding prefix). If the batched integration fails or is non-finite, the
    epoch falls back to integrating each prefix on its own, so one diverging
    prefix cannot stall the others.

    Step cap: every solve (batched or fallback) is aborted after
    max_steps dopri5 step attempts. A capped batched solve falls back to
    per-prefix solves, so only the prefix that is actually stiff loses the
    epoch (skipped, like any failed solve). A prefix capped in cap_patience
    consecutive epochs stops training and keeps its best checkpoint --
    otherwise a prefix stuck in a stiff region (no dropout, so the same theta
    every epoch) would spend max_steps on every remaining epoch. Uncapped
    fits of 20 plain location-years reached at
    most 3,531 steps; a 2,000 cap would have touched 3 of 20 fits, costing
    <= 2.5 % training loss while cutting their time up to ~95 %; without a
    cap, stiff fits exhausted memory (~0.45 MB per step for backprop).

    loss: transform-the-response or transform-both-sides (see LOSSES and _in_target_space).

    Returns a list of (theta, loss_hist, best_loss, info), one per prefix, in
    order. The loop is shared, so
    info's elapsed time and fallback count are per batch, not per prefix.
    """
    loss_kind = loss  # `loss` is the per-epoch loss value below
    _in_target_space(torch.zeros(1), loss_kind)  # reject an unknown loss before any training
    n_pref, T_full = len(prefixes), len(norm_full)  # integrate the whole window, whatever its length
    n_params = N_PARAMS_M3_CLIMATE if climate else N_PARAMS_M3
    units = []  # one dict per prefix: params, current_theta, checkpoint, restore
    for t in prefixes:
        torch.manual_seed(seed)  # same initialization as a separate fit
        model = _build_forecaster(method, n_params, climate)
        prefix_input = norm_full[:t]
        units.append({
            "params": list(model.parameters()),
            "theta": lambda model=model, x=prefix_input: model.predict(x),
            "checkpoint": lambda model=model: {k: v.detach().clone() for k, v in model.state_dict().items()},
            "restore": lambda ckpt, model=model: model.load_state_dict(ckpt),
        })
        units[-1]["rng"] = torch.get_rng_state()  # this prefix's own stream, as in a separate fit
    opts = [torch.optim.AdamW(u["params"], lr=lr, weight_decay=1e-6) for u in units]
    targets = [torch.as_tensor(norm_full[:t], dtype=torch.float32) for t in prefixes]
    crit = nn.MSELoss()
    if climate:  # (n_pref, T_full): one weather series per prefix (prefix_weather)
        temperature_arr = torch.as_tensor(np.asarray(temperature), dtype=torch.float32)
        rainfall_arr = torch.as_tensor(np.asarray(rainfall), dtype=torch.float32)
        assert temperature_arr.shape == rainfall_arr.shape == (n_pref, T_full), temperature_arr.shape

    def integrate(theta, stats, rows):  # theta: (N, n_params), rows: the N prefixes' indices -> (N, T_full) cumulative
        if climate:
            return integrate_m3_climate_batched(theta, temperature_arr[rows], rainfall_arr[rows], T_full,
                                                stats=stats, max_steps=max_steps)
        return integrate_m3_batched(theta, T_full, stats=stats, max_steps=max_steps)

    # Solver cost per epoch (forward solves only, batched + any fallback solves;
    # shared by the prefixes; results.json schema 2).
    steps_hist, nfe_hist = [], []

    best_loss = [float("inf")] * n_pref
    best_ckpt = [u["checkpoint"]() for u in units]
    loss_hist = [[] for _ in prefixes]  # one entry per epoch, None = no loss
    best_epoch = [None] * n_pref
    n_skipped_epochs, n_skipped_steps = [0] * n_pref, [0] * n_pref
    n_fallback_epochs = 0
    n_capped_epochs, consecutive_capped = [0] * n_pref, [0] * n_pref
    stopped_epoch = [None] * n_pref  # epoch at which a prefix stopped after cap_patience capped epochs
    t_start, c_start = time.perf_counter(), time.process_time()
    progress = _Progress(f"{method} t=" + "/".join(str(t) for t in prefixes), epochs, progress_path)

    def report(ep):
        progress.update(ep, "  ".join(
            f"t={t}: " + ("--" if not loss_hist[i] or loss_hist[i][-1] is None else f"{loss_hist[i][-1]:.4f}")
            + f" (best {best_loss[i]:.4f})" for i, t in enumerate(prefixes)))

    def unit_theta(u):  # forward pass under this prefix's own random-number state
        torch.set_rng_state(u["rng"])
        th = u["theta"]()
        u["rng"] = torch.get_rng_state()
        return th

    for ep in range(epochs):
        live = [i for i in range(n_pref) if stopped_epoch[i] is None]
        if not live:  # every prefix stopped by the step cap: nothing left to train
            break
        thetas = {i: unit_theta(units[i]) for i in live}  # each (n_params,)
        theta = torch.stack([thetas[i] for i in live])  # (n_live, n_params)
        ep_stats = {}
        rows = {i: None for i in live}
        capped = set()
        batched_ok = False
        try:
            cum = integrate(theta, ep_stats, live)
            if torch.isfinite(cum).all():
                rows = dict(zip(live, cum))
                batched_ok = True
        except Exception:
            pass
        if not batched_ok:  # fallback: integrate each live prefix on its own
            n_fallback_epochs += 1
            for i in live:
                try:
                    rows[i] = integrate(thetas[i].unsqueeze(0), ep_stats, [i])[0]
                except StepCapExceeded:
                    capped.add(i)
                except Exception:
                    pass

        losses = {}
        for i in live:
            if rows[i] is None:
                continue
            pred_inc = torch.diff(rows[i], prepend=torch.zeros(1))
            loss = crit(_in_target_space(pred_inc[:prefixes[i]], loss_kind), targets[i])
            if torch.isfinite(loss):
                losses[i] = loss
        active = [i for i in live if i in losses]
        steps_hist.append(ep_stats.get("steps")); nfe_hist.append(ep_stats.get("nfe"))
        for i in range(n_pref):
            if i not in live:
                loss_hist[i].append(None)  # stopped earlier: not trained, not counted as skipped
            elif i not in losses:
                loss_hist[i].append(None); n_skipped_epochs[i] += 1
        for i in live:
            if i in capped:
                n_capped_epochs[i] += 1; consecutive_capped[i] += 1
                if consecutive_capped[i] >= cap_patience:  # stuck in a stiff region: stop, keep best
                    stopped_epoch[i] = ep
            else:
                consecutive_capped[i] = 0
        if not active:
            report(ep)
            continue

        for i in active:  # checkpoint BEFORE the step: the loss belongs to the current weights
            loss_val = losses[i].item()
            loss_hist[i].append(loss_val)
            if loss_val < best_loss[i]:
                best_loss[i] = loss_val
                best_ckpt[i] = units[i]["checkpoint"]()
                best_epoch[i] = ep
        for o in opts:
            o.zero_grad(set_to_none=True)
        torch.stack([losses[i] for i in active]).sum().backward()  # unit i's grads = d loss_i / d its own params
        for i in active:
            if all(p.grad is None or torch.isfinite(p.grad).all() for p in units[i]["params"]):
                opts[i].step()
            else:
                n_skipped_steps[i] += 1
        report(ep)

    progress.close()
    for h in loss_hist:  # the loop may have ended early (every prefix stopped): keep one entry per epoch
        h.extend([None] * (epochs - len(h)))
    elapsed = time.perf_counter() - t_start
    cpu = time.process_time() - c_start  # this process's CPU time (1 torch thread under --all): unaffected by other workers waiting for cores
    out = []
    for i in range(n_pref):
        units[i]["restore"](best_ckpt[i])
        with torch.no_grad():
            theta_i = unit_theta(units[i])
        out.append((theta_i, loss_hist[i], best_loss[i], {
            "best_epoch": best_epoch[i], "n_skipped_epochs": n_skipped_epochs[i],
            "n_skipped_steps": n_skipped_steps[i], "elapsed_seconds_shared": elapsed,
            "cpu_seconds_shared": cpu,
            "n_fallback_epochs_shared": n_fallback_epochs, "cal_mse_kind": "best_training_loss",
            "solver_steps_hist_shared": steps_hist, "solver_nfe_hist_shared": nfe_hist,
            "n_capped_epochs": n_capped_epochs[i], "stopped_epoch": stopped_epoch[i],
        }))
    return out


def evaluate_on_year_m3(theta, norm_target, *, climate, temperature=None, rainfall=None, loss=DEFAULT_LOSS):
    """Compute MSE on the whole window's Model 3 trajectory vs the whole-window target,
    with the prediction in the loss's target space (_in_target_space).

    Returns (mse, prediction in target space, ODE output as it is); the last two are
    None when the solve fails or blows up.

    Method-agnostic -- theta is already a plain tensor by this point,
    regardless of whether it came from a free parameter or a network's
    forward pass. Rejects numerically blown-up-but-finite predictions:
    isfinite() alone lets through values like 1e21 (still under
    float32's ~3.4e38 ceiling) that are physically nonsensical given
    observed normalized incidence stays within a few x10 of 1.0 everywhere.
    """
    target = torch.as_tensor(norm_target, dtype=torch.float32)
    T_full = len(target)
    with torch.no_grad():
        try:
            if climate:
                temperature_arr = torch.as_tensor(temperature, dtype=torch.float32)
                rainfall_arr = torch.as_tensor(rainfall, dtype=torch.float32)
                pred_cum = integrate_m3_climate_batched(
                    theta.unsqueeze(0), temperature_arr, rainfall_arr, T_full,
                ).squeeze(0)
            else:
                pred_cum = integrate_m3_batched(theta.unsqueeze(0), T_full).squeeze(0)
            pred_inc = torch.diff(pred_cum, prepend=torch.zeros(1))
            if not torch.isfinite(pred_inc).all():
                return float("nan"), None, None
            pred = _in_target_space(pred_inc, loss)
            scale = max(float(target.abs().max()), 1.0)
            if float(pred.abs().max()) > 100 * scale:
                return float("nan"), None, None
            return nn.MSELoss()(pred[:len(target)], target).item(), pred.numpy(), pred_inc.numpy()
        except Exception:
            return float("nan"), None, None


def run_calibration(norm_full, prefixes, epochs, lr, seed, *, method="cnn", climate=False,
                     temperature=None, rainfall=None, temperature_clim=None, rainfall_clim=None,
                     progress_path=None, max_steps=None, cap_patience=5, loss=DEFAULT_LOSS):
    """Calibrate on a prefix of norm_full (the fit target, log1p(weekly cases)) and
    evaluate on the whole window's trajectory, both in the target's space (for
    transform-both-sides, `pred` is log1p of the ODE output and `pred_ode_output` the output itself).
    Climate-forced: each prefix is fitted and evaluated with prefix_weather (observed up to
    the prefix, climatology after).
    """
    full_len = len(norm_full)
    prefixes = [p for p in prefixes if p <= full_len]
    if climate:
        temp_p = [prefix_weather(temperature, temperature_clim, t) for t in prefixes]
        rain_p = [prefix_weather(rainfall, rainfall_clim, t) for t in prefixes]
    else:
        temp_p = rain_p = [None] * len(prefixes)
    # All prefixes in one batched integration per epoch -- see fit_epiyear_m3_batched.
    fits = fit_epiyear_m3_batched(
        norm_full, prefixes, method=method, climate=climate,
        temperature=np.stack(temp_p) if climate else None, rainfall=np.stack(rain_p) if climate else None,
        epochs=epochs, lr=lr, seed=seed, progress_path=progress_path,
        max_steps=max_steps, cap_patience=cap_patience, loss=loss,
    )
    results = []
    for pref_len, (theta, loss_hist, best_loss, info), temp, rain in zip(prefixes, fits, temp_p, rain_p):
        mse_full, pred_full, pred_ode = evaluate_on_year_m3(
            theta, norm_full, climate=climate, temperature=temp, rainfall=rain, loss=loss,
        )
        results.append({
            "prefix": pref_len, "cal_mse": best_loss, "full_mse": mse_full,
            "pred": pred_full, "target": norm_full,
            "theta": theta, "loss_hist": loss_hist, "target_space": "log1p_cases", **info,
            **({"pred_ode_output": pred_ode} if loss != DEFAULT_LOSS else {}),
            **({"temperature": temp, "rainfall": rain} if climate else {}),
        })
    return results


# ── Plotting ──────────────────────────────────────────────────────

def plot_fits_single_year(results, data, loc_name, save_path):
    """Single-subplot overlay: one representative year, not two -- see
    src.utils.epiyear.diverged() for the not-shown criterion.

    Distinct (not gradient) colors per prefix: the old viridis
    colorbar made sense across 13 evenly-spaced prefixes, but reads poorly
    with only 3 (PREFIXES=[4,28,52] --) --
    three points on a continuous scale look like an odd, uneven gradient
    rather than a meaningful progression. Categorical colors plus a normal
    legend communicate "3 distinct fits" more directly than a colorbar can.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    # Cove-style categorical palette, slots 1/2/6 (blue/orange/green) --
    # picked for max distinctiveness at just 3 series, not a hue ramp.
    # One color per prefix in order (prefix lengths differ between windows ).
    palette = ["#2a78d6", "#eda100", "#e34948", "#1baf7a", "#6250d6", "#e87ba4"]
    prefix_colors = {p: palette[i % len(palette)] for i, p in enumerate(sorted(r["prefix"] for r in results))}
    fallback_colors = palette

    target = data["norm"]
    T = len(target)
    weeks = range(1, T + 1)
    ax.bar(weeks, target, width=0.6, color="#B0BEC5", alpha=0.6, label="Observed", zorder=1)

    n_diverged = sum(1 for res in results if diverged(res))
    fallback_i = 0
    for res in results:
        if diverged(res):
            continue
        if res["prefix"] in prefix_colors:
            color = prefix_colors[res["prefix"]]
        else:
            color = fallback_colors[fallback_i % len(fallback_colors)]
            fallback_i += 1
        ax.plot(weeks, res["pred"], color=color, linewidth=1.6, alpha=0.9,
                 label=f"prefix={res['prefix']}", zorder=2)

    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5, zorder=0)
    title = f"{loc_name} — {data['year']}"
    if n_diverged:
        title += f"  ({n_diverged}/{len(results)} prefixes diverged, not shown)"
    ax.set_title(title)
    ax.set_xlabel("Week of the epidemic window")
    ax.set_ylabel("log1p(weekly cases)")
    ax.legend(loc="upper right", title="Weeks used for calibration")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


# ── Orchestration ─────────────────────────────────────────────────

def run_location_single_year(iso, admin1, year, *, method, climate, scale, epochs, lr, seed, save_dir_base,
                              full_only=False, max_steps=None, cap_patience=5, loss=DEFAULT_LOSS):
    """Progressive-prefix sweep for one location's one representative year.

    save_dir includes year (not just iso/admin1) -- each
    location now contributes two years, which would otherwise collide on
    the same directory.

    year: the epidemic window's onset date.

    full_only: diagnostic override -- fit only the whole window. Each prefix is fit from scratch with no
    cross-prefix weight sharing, so the whole-window result is identical
    either way; this only skips the shorter prefixes.
    """
    t_window, c_window = time.perf_counter(), time.process_time()  # whole window: load, fits, evaluation, plots
    data = load_window(iso, admin1, year, climate=climate, scale=scale)
    loc_name = f"{iso}/{admin1}"
    save_dir = f"{save_dir_base}/{iso}_{admin1.replace(' ', '_')}_{year}"
    os.makedirs(save_dir, exist_ok=True)

    n_weeks = len(data["norm"])
    prefixes = [n_weeks] if full_only else prefixes_for(n_weeks)

    n_params = N_PARAMS_M3_CLIMATE if climate else N_PARAMS_M3
    tag = f"{method} Model 3 + climate" if climate else f"{method} Model 3"
    extra = f", T={data['temperature'].mean():.1f}C, R={data['rainfall'].mean():.1f}mm" if climate else ""
    print(f"Location: {loc_name}  window={year} to {data['window']['end']}  scale={scale}  ({tag}, {n_params} params)")
    print(f"  {len(data['norm'])} weeks, {np.nansum(data['cases']):.0f} cases, prior={data['prior']:.1f}{extra}")
    print(f"\n=== {year} — prefixes {prefixes}{' (full-window-only diagnostic run)' if full_only else ''} ===", flush=True)
    print(f"  target = log1p(weekly cases); MSE in that space; loss = {loss}", flush=True)
    print(f"{'Prefix':>8s} {'Train MSE':>10s} {'Full MSE':>10s}", flush=True)
    print("-" * 30, flush=True)

    results = run_calibration(
        data["norm"], prefixes, epochs, lr, seed, method=method,
        climate=climate, temperature=data.get("temperature"), rainfall=data.get("rainfall"),
        temperature_clim=data.get("temperature_clim"), rainfall_clim=data.get("rainfall_clim"),
        progress_path=f"{save_dir}/progress.txt",
        max_steps=max_steps, cap_patience=cap_patience, loss=loss,
    )
    for r in results:
        print(f"{r['prefix']:>8d} {r['cal_mse']:>10.4f} {r['full_mse']:>10.4f}", flush=True)

    try:
        set_tracking_uri(MLFLOW_TRACKING_URI)
        set_experiment(_experiment_name(save_dir_base, method, climate, loss))
        with start_run(run_name=f"{iso}_{admin1.replace(' ', '_')}_{year}"):
            log_params({"iso": iso, "admin1": admin1, "window": year, "scale": scale, "method": method,
                        "epochs": epochs, "lr": lr, "seed": seed, "n_params": n_params, "loss": loss})
            for k, r in enumerate(results):  # keyed by prefix rank (frac1..frac4), lengths differ between windows
                log_metrics({f"frac{k + 1}_train_mse": r["cal_mse"]})
                log_metrics({f"frac{k + 1}_full_mse": r["full_mse"]})
    except Exception as e:
        print(f"[MLflow skipped: {e}]", flush=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([x["prefix"] for x in results], [x["full_mse"] for x in results],
             marker="o", color="#E53935", linewidth=2, markersize=5, label=f"{year}")
    ax.set_xlabel("Weeks of data used for calibration")
    ax.set_ylabel("Whole-window MSE")
    ax.set_title(f"{loc_name} {year}: how much of the epidemic is needed for a good whole-window fit? ({tag})")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(_figure_path(save_dir, "calibration_curve", loss), dpi=600, bbox_inches="tight")
    plt.close(fig)

    plot_fits_single_year(results, data, loc_name, _figure_path(save_dir, "fit_overlay", loss))

    record = {
        "schema_version": RESULTS_JSON_SCHEMA_VERSION,
        "iso": iso, "admin1": admin1, "year": year, "scale": scale,
        "window": data["window"], "prefix_fractions": PREFIX_FRACTIONS,
        "method": method, "climate": climate, "n_params": n_params,
        **_network_info(method, n_params),
        "theta_names": list(M3_CLIMATE_LEARNABLE_PARAMS if climate else M3_LEARNABLE_PARAMS),
        "epochs": epochs, "lr": lr, "seed": seed,
        "max_solver_steps": max_steps, "cap_patience": cap_patience if max_steps else None,
        "full_only": full_only, "target_space": "log1p_cases", "loss": loss,
        "solver": ODE_SOLVER, "c_h0": C_H0, "time_axis": "week0", "checkpoint": "before_step",
        "network_output_init": ("literature_start" if method in _FORECASTER_CLASSES else None),
        "output_activation": ("exp" if method in _FORECASTER_CLASSES else None),
        "git": _git_state(), "torch_version": torch.__version__, "cpu_model": _cpu_model(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_cases": float(np.nansum(data["cases"])), "prior": float(data["prior"]),
        "cases": data["cases"],
    }
    if climate:  # observed weather and its climatology; each prefix's own series is in record["prefixes"]
        record["temperature"] = data["temperature"]
        record["rainfall"] = data["rainfall"]
        record["temperature_clim"] = data["temperature_clim"]
        record["rainfall_clim"] = data["rainfall_clim"]
        record["weather_after_prefix"] = "climatology_30y_same_iso_week"
    record["prefixes"] = results
    # Wall time depends on how many other windows share the cores (--all); CPU time does not.
    record["wall_seconds"] = time.perf_counter() - t_window
    record["cpu_seconds"] = time.process_time() - c_window
    _save_results_json(save_dir, record)
    try:  # progress.txt only matters while the fit runs; keep the tracked results dir clean
        os.remove(f"{save_dir}/progress.txt")
    except OSError:
        pass
    print(f"\nDone. {save_dir}/")


class _Tee:
    """Mirrors writes to multiple streams -- lets a single-location run keep
    live console output while also persisting the same progressive.log a
    --all worker would produce."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _run_location_worker(iso, admin1, year, scale, method, climate, epochs, lr, seed, save_dir_base,
                          full_only=False, max_steps=None, cap_patience=5, loss=DEFAULT_LOSS):
    """Multiprocessing worker: run one location-year's calibration,
    redirecting stdout/stderr to its own log file so parallel workers
    don't interleave output on the terminal. Returns
    (iso, admin1, year, ok, error_or_None, elapsed_seconds).

    out_dir includes year (not just iso/admin1) -- each
    location now contributes two years, which would otherwise collide.

    Timing: elapsed is measured at this call boundary, wrapping
    run_location_single_year from the outside -- deliberately not inside
    the epoch loop, where an earlier attempt at per-epoch timing
    instrumentation accidentally moved the checkpoint-save logic and
    corrupted results. Appended to
    results/logs/timing_summary.log; short single-line appends are atomic
    on POSIX even across the several worker processes writing concurrently.
    """
    torch.set_num_threads(1)
    safe = admin1.replace(" ", "_")
    out_dir = f"{save_dir_base}/{iso}_{safe}_{year}"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)

    start, cpu_start = time.time(), time.process_time()
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    with open(f"{out_dir}/progressive.log", "w", buffering=1) as log_file:
        sys.stdout = log_file
        sys.stderr = log_file
        try:
            run_location_single_year(iso, admin1, year, method=method, climate=climate, scale=scale,
                                      epochs=epochs, lr=lr, seed=seed, save_dir_base=save_dir_base,
                                      full_only=full_only,
                                      max_steps=max_steps, cap_patience=cap_patience, loss=loss)
            result = (iso, admin1, year, True, None)
        except Exception as e:
            result = (iso, admin1, year, False, str(e))
        finally:
            sys.stdout, sys.stderr = orig_stdout, orig_stderr

    elapsed = time.time() - start
    cpu = time.process_time() - cpu_start  # CPU time of this worker only: not inflated by other windows competing for cores
    with open("results/logs/timing_summary.log", "a") as f:
        f.write(f"{method} {iso} {admin1} {year} elapsed={elapsed:.0f}s cpu={cpu:.0f}s\n")
    return result + (elapsed,)


# ── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Model 3 calibration, any method, 10 locations (5 admin0 + 5 admin1) x 2 epidemic windows"
    )
    ap.add_argument("--method", choices=METHODS, default=["cnn"], nargs="+",
                     help="one or more of: a from-scratch neural forecaster "
                          "with a matched ~5.9k-weight budget (cnn, gru, transformer, fnn; default cnn), "
                          "Multiple methods (--all only) run sequentially, "
                          "one full batch at a time, e.g. --method cnn gru transformer fnn.")
    ap.add_argument("--climate", action="store_true",
                     help="Use the Abdelrazec-Gumel climate-forced Model 3 (17 params) instead of plain Model 3 (14 params)")
    ap.add_argument("--iso", type=str, default=None)
    ap.add_argument("--admin1", type=str, default=None,
                     help="Omit for an admin0 (national) location -- defaults to \"NATIONAL\"")
    ap.add_argument("--window", type=str, default=None, dest="year",
                     help="Epidemic window by onset date, e.g. 2019-01-28 (see --list)")
    ap.add_argument("--test", action="store_true",
                     help=f"Shortcut for the hardest window to fit "
                          f"({TEST_WINDOW[0]}/{TEST_WINDOW[1]}/{TEST_WINDOW[2]}) "
                          f"instead of --iso/--admin1/--window -- for smoke-testing a code change. "
                          f"Combine with a low --epochs for speed; epochs is not reduced automatically.")
    ap.add_argument("--all", action="store_true", help="Run all 20 epidemic windows (10 locations x 2 epidemics, parallel)")
    ap.add_argument("--max-steps", type=int, default=2000, dest="max_steps",
                     help="Per-solve cap on dopri5 step attempts (default 2000; 0 = no cap). A capped epoch "
                          "is skipped; see --cap-patience.")
    ap.add_argument("--cap-patience", type=int, default=5, dest="cap_patience",
                     help="Stop a prefix's fit after this many consecutive capped epochs, keeping its "
                          "best checkpoint (default 5).")
    ap.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                     help="With --all: skip windows whose save dir already has a results.json "
                          "(e.g. reuse finished fits; results from before results.json existed are rerun).")
    ap.add_argument("--highest-only", action="store_true",
                     help="With --all: run only each location's larger epidemic "
                          "(LOCATIONS_EPIDEMIC_WINDOWS_HIGHEST), not all 20.")
    ap.add_argument("--full-only", action="store_true", dest="full_only",
                     help="Diagnostic-only override: fit only the whole window (no shorter prefixes). Each prefix "
                          "is a from-scratch fit, so this does not change the whole-window result.")
    ap.add_argument("--workers", type=int, default=PHYSICAL_CORES,
                     help=f"Max parallel workers for --all. Default: this machine's physical cores "
                          f"({PHYSICAL_CORES}, src/config/constant.py). More workers than cores slows every "
                          "fit: 8 on 4 cores ~1.8x slower per fit, 10-way ~23x "
                          "(2026-09-16/17).")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loss", choices=LOSSES, default=DEFAULT_LOSS,
                     help="transform-the-response (default, the paper's fit): MSE(ODE output, log1p(cases)); "
                          "transform-both-sides: MSE(log1p(ODE output), log1p(cases)). Default save dir "
                          "results/fits/{loss}/.")
    ap.add_argument("--save-dir", type=str, default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    max_steps = args.max_steps if args.max_steps > 0 else None  # 0 = no step cap

    if args.list:
        meta = pd.read_csv(f"{_DATA_DIR}/windows_epidemic/metadata.csv")
        for iso, admin1, window, scale in LOCATIONS_EPIDEMIC_WINDOWS:
            row = meta[(meta["iso"] == iso) & (meta["admin1"] == admin1) & (meta["window"] == window)].iloc[0]
            print(f"  --iso {iso}" + (f" --admin1 \"{admin1}\"" if scale == "admin1" else "")
                  + f" --window {window}   ({scale}, {row['n_weeks']} weeks, prefixes {prefixes_for(row['n_weeks'])})")
        sys.exit(0)

    if args.test:
        if args.all or args.iso:
            raise SystemExit("--test is a shortcut for a single window -- don't combine with --all/--iso/--admin1/--window.")
        args.iso, args.admin1, args.year, _ = TEST_WINDOW

    if args.all:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        locations = LOCATIONS_EPIDEMIC_WINDOWS_HIGHEST if args.highest_only else LOCATIONS_EPIDEMIC_WINDOWS
        n_prefixes = 1 if args.full_only else len(PREFIX_FRACTIONS)
        os.makedirs("results/logs", exist_ok=True)
        ctx = multiprocessing.get_context("spawn")
        for method in args.method:
            save_dir_base = args.save_dir or _default_save_dir(method, args.climate, args.loss)
            todo = locations
            if args.skip_existing:
                todo = [loc for loc in locations if not os.path.exists(
                    f"{save_dir_base}/{loc[0]}_{loc[1].replace(' ', '_')}_{loc[2]}/results.json")]
                print(f"=== {method}: --skip-existing: {len(locations) - len(todo)} of {len(locations)} "
                      f"windows already have results.json, running {len(todo)} ===", flush=True)
            print(f"=== {method}: launching {len(todo)} windows, "
                  f"climate={args.climate}, loss={args.loss}, {args.epochs} epochs, "
                  f"{n_prefixes} prefixes each{' (full-window-only diagnostic run)' if args.full_only else ''} ===",
                  flush=True)
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as executor:
                futures = {
                    executor.submit(_run_location_worker, iso, admin1, year, scale, method, args.climate,
                                     args.epochs, args.lr, args.seed, save_dir_base, args.full_only,
                                     max_steps, args.cap_patience, args.loss): (iso, admin1, year)
                    for iso, admin1, year, scale in todo
                }
                for future in as_completed(futures):
                    iso, admin1, year = futures[future]
                    try:
                        result = future.result()
                        ok, err, elapsed = result[3], result[4], result[5]
                        status = f"OK ({elapsed:.0f}s)" if ok else f"FAILED: {err}"
                    except Exception as e:
                        status = f"CRASHED: {e}"
                    print(f"Completed: {iso}/{admin1}/{year}  [{status}]", flush=True)
            print(f"=== {method}: all {len(todo)} windows done! ===", flush=True)
        if len(args.method) > 1:
            print(f"=== ALL METHODS COMPLETE: {' '.join(args.method)} ===", flush=True)
            print("Per-location timing: results/logs/timing_summary.log", flush=True)
    else:
        if len(args.method) > 1:
            raise SystemExit("Multiple --method values are only supported with --all.")
        method = args.method[0]
        save_dir_base = args.save_dir or _default_save_dir(method, args.climate, args.loss)
        if not (args.iso and args.year):
            raise SystemExit(f"Provide --iso/--window (+ --admin1 for a regional location), or use --all/--list. "
                              f"Fixed set: {LOCATIONS_EPIDEMIC_WINDOWS}")
        admin1 = args.admin1 or "NATIONAL"
        scale = "admin1" if args.admin1 else "admin0"
        save_dir = f"{save_dir_base}/{args.iso}_{admin1.replace(' ', '_')}_{args.year}"
        os.makedirs(save_dir, exist_ok=True)
        orig_stdout = sys.stdout
        with open(f"{save_dir}/progressive.log", "w", buffering=1) as log_file:
            sys.stdout = _Tee(orig_stdout, log_file)
            try:
                run_location_single_year(args.iso, admin1, args.year, method=method, climate=args.climate,
                                         scale=scale, epochs=args.epochs, lr=args.lr, seed=args.seed,
                                         save_dir_base=save_dir_base, full_only=args.full_only,
                                         max_steps=max_steps,
                                         cap_patience=args.cap_patience, loss=args.loss)
            finally:
                sys.stdout = orig_stdout
