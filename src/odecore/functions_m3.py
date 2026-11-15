"""Model 3 ODE — Lizarralde-Bejarano adult-only dengue model (no climate).

7 state variables + 1 cumulative tracker = 8 ODE states:
  C_H, Ms, Me, Mi, Hs, He, Hi, Hr

Running-CV normalized space: states and parameters are in natural
(normalized) space.  C_H starts at 0.01.  Parameters are NOT directly
interpretable as biological rates; they are optimised for predictive
fidelity only.
"""

import torch
from torchdiffeq import odeint
from src.utils import smooth_safe_divide

# State-variable order for the M3 ODE (8 states).
M3_STATE_ORDER = ["C_H", "Ms", "Me", "Mi", "Hs", "He", "Hi", "Hr"]

# Initial conditions that are learnable (post-softplus, in log1p space).
# ALL ICs learned — matching the full model where all 10 ICs are learnable.
M3_LEARNABLE_ICS = ["Ms", "Me", "Mi", "Hs", "He", "Hi", "Hr"]

# Epidemiological rates — all learnable EXCEPT mu_h (fixed, matching mu_H=0.0004).
M3_LEARNABLE_RATES = [
    "Lambda",  # mosquito recruitment
    "mu_m",  # mosquito mortality
    "theta_m",  # mosquito extrinsic incubation
    "beta_m",  # mosquito → human transmission
    "theta_h",  # human incubation
    "beta_h",  # human → mosquito transmission
    "gamma_h",  # human recovery
]

# All learnable params for Model 3.
M3_LEARNABLE_PARAMS = M3_LEARNABLE_ICS + M3_LEARNABLE_RATES  # 14 params

# Fixed params — values from the full model's params.yaml.
M3_FIXED_DEFAULTS = {
    "mu_h": 0.0004,  # human natural mortality (same as mu_H in params.yaml)
}

# Solver settings and the cumulative tracker's initial value, shared by both
# integrators (this file and functions_m3_climate.py) and recorded in results.json.
ODE_SOLVER = {"method": "dopri5", "rtol": 1e-5, "atol": 1e-7}
C_H0 = 0.01


class StepCapExceeded(RuntimeError):
    """Raised when one solve exceeds its step cap (see solver_rhs)."""


def solver_rhs(rhs, stats=None, max_steps=None):
    """Wrap an RHS for odeint, optionally counting solver work and capping it.

    stats: a dict to count into -- "steps" (step attempts, what max_steps limits),
        "accepted", "rejected" and "nfe" (RHS evaluations). Counts accumulate
        across calls. Uses torchdiffeq's callback_step / callback_accept_step /
        callback_reject_step hooks, so the solver itself is untouched.
    max_steps: raise StepCapExceeded as soon as THIS solve exceeds that many step
        attempts (counted per solve, not accumulated in `stats`). Aborting
        mid-solve also frees the autograd graph built so far, bounding memory as
        well as time.
    """
    if stats is None and max_steps is None:
        return rhs
    stats = {} if stats is None else stats
    for key in ("steps", "accepted", "rejected", "nfe"):
        stats.setdefault(key, 0)
    n_this_solve = [0]

    def f(t, y):
        stats["nfe"] += 1
        return rhs(t, y)

    def on_step(t0, y0, dt):
        stats["steps"] += 1
        n_this_solve[0] += 1
        if max_steps is not None and n_this_solve[0] > max_steps:
            raise StepCapExceeded(f"solve exceeded {max_steps} step attempts")

    def bump(key):
        def cb(t0, y0, dt):
            stats[key] += 1
        return cb
    f.callback_step = on_step
    f.callback_accept_step = bump("accepted")
    f.callback_reject_step = bump("rejected")
    return f

# Literature starting values of the parameters (any name not listed
# falls back to 1.0). Every value below is Lizarralde-Bejarano 2020 Table 1's
# PER-WEEK column (not the per-day column, and not a per-year rescaling of
# either) -- theta_m, beta_m, beta_h, theta_h, gamma_h, mu_m are Table 3's
# fitted per-week point estimates for this exact model (Model 3,
# adult-only, same parameter names) -- genuine per-capita rates, so they
# carry over unchanged regardless of raw-count vs. normalized state.
# Lambda uses the same dimensional-consistency argument as the climate
# variant's Lambda_base: at equilibrium dMs/dt=0 requires Lambda=mu_m*Ms,
# and targeting Ms~=1 (this project's IC, vs. Lizarralde's raw ~1.2M)
# gives Lambda=mu_m*1.0=0.196=~0.2 (per week) rather than Lizarralde's own
# non-identifiable, unnormalized fitted Lambda. All seven remain
# learnable -- these are starting points, not fixed values.
M3_LEARNABLE_DEFAULTS = {
    "Lambda": 0.2,
    "mu_m": 0.196,
    "theta_m": 0.580,
    "beta_m": 0.134,
    "beta_h": 1.717,
    "theta_h": 0.790,
    "gamma_h": 1.750,
}


def m3_batched_rhs(t, y, params):
    """Vectorized M3 ODE right-hand side for batched integration.

    Args:
        t: scalar (unused but required by torchdiffeq)
        y: (N, 8) — state vectors [C_H, Ms, Me, Mi, Hs, He, Hi, Hr]
        params: (N, 14) — [Ms,Me,Mi,Hs,He,Hi,Hr, Lambda,mu_m,
                            theta_m,beta_m,theta_h,beta_h,gamma_h]

    Returns:
        dy: (N, 8)

    Note: mu_h=0.0004 is fixed (not in params).
    """
    C_H, Ms, Me, Mi, Hs, He, Hi, Hr = y.T
    L   = params[:, 7];  mum = params[:, 8];  thm = params[:, 9]
    bm  = params[:, 10]; thh = params[:, 11]; bh  = params[:, 12]
    gh  = params[:, 13]
    muh = M3_FIXED_DEFAULTS["mu_h"]
    M = Ms + Me + Mi; H = Hs + He + Hi + Hr
    Hi_f = smooth_safe_divide(Hi, H); Mi_f = smooth_safe_divide(Mi, M)
    return torch.stack([
        thh * He,
        L - bm * Hi_f * Ms - mum * Ms,
        bm * Hi_f * Ms - (thm + mum) * Me,
        thm * Me - mum * Mi,
        muh * H - bh * Mi_f * Hs - muh * Hs,
        bh * Mi_f * Hs - (thh + muh) * He,
        thh * He - (gh + muh) * Hi,
        gh * Hi - muh * Hr,
    ], dim=1)


def integrate_m3_batched(params, T=52, stats=None, max_steps=None):
    """Integrate M3 ODE for a batch of parameter sets.

    Args:
        params: (N, 14) — [Ms,Me,Mi,Hs,He,Hi,Hr, Lambda,mu_m,
                            theta_m,beta_m,theta_h,beta_h,gamma_h]
        stats: optional dict; if given, solver step attempts / accepted /
           rejected steps and RHS evaluations are added to it (see solver_rhs).
        max_steps: optional per-solve cap on step attempts; raises
           StepCapExceeded when exceeded (see solver_rhs).
        T: number of weeks to integrate. The time grid is one point per week, so
           T must be the window's length in weeks; any other value would space the
           evaluation points at a non-integer fraction of a week.

    Returns:
        cum: (N, T) — cumulative incidence C_H(k) - C_H(0) at weeks k = 1..T
             (C_H(0) = C_H0 at week 0); diff(cum, prepend=0) is the weekly incidence
    """
    N, dev = params.shape[0], params.device
    y0 = torch.zeros(N, 8, device=dev)
    y0[:, 0] = C_H0
    y0[:, 1] = params[:, 0]; y0[:, 2] = params[:, 1]; y0[:, 3] = params[:, 2]
    y0[:, 4] = params[:, 3]; y0[:, 5] = params[:, 4]; y0[:, 6] = params[:, 5]
    y0[:, 7] = params[:, 6]
    # One grid point per week, t = 0..T: every rate constant is therefore per week,
    # matching the units of Lizarralde-Bejarano's own table. The initial state sits
    # at t = 0, before the first observation, so week k's incidence is
    # C_H(k) - C_H(k-1) for k = 1..T and week 1 is a genuine model output.
    t = torch.linspace(0, T, T + 1, device=dev, dtype=params.dtype)
    # Adaptive dopri5: ~300 RHS evaluations per solve, within ~1e-5 relative of a
    # rtol=1e-10 reference.
    sol = odeint(
        solver_rhs(lambda t, y: m3_batched_rhs(t, y, params), stats, max_steps), y0, t, **ODE_SOLVER,
    )

    # Cumulative incidence since week 0 at weeks 1..T, so that every caller's
    # diff(prepend=0) yields the weekly incidence of weeks 1..T.
    return (sol[1:, :, 0] - sol[0, :, 0]).T  # (N, T)
