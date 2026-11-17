"""Model 3 ODE + Abdelrazec-Gumel 2017 climate forcing.

Grafts climate-dependent mosquito recruitment (Lambda(T,R)) and adult
mortality (mu_m(T)) onto Model 3's already-collapsed adult-only skeleton
(src/odecore/functions_m3.py), reusing the exact functional forms already
implemented in the legacy climate model (src/odecore/functions.py's
u_b/v_b/mu_M) but computed directly here rather than through
compute_meteorology_vars -- that function unconditionally computes E/L/P
aquatic-stage climate responses Model 3 has no use for, and looping over
them on every RHS evaluation would work against the whole point of
choosing M3 (fewer states, cheaper per-step cost) over climate-forced
Model 1.

A caveat on this pairing: Lambda was already one
of only two non-identifiable parameters in Lizarralde's Model 3, even as
a plain constant, so splitting it into a multi-parameter climate response
may not improve on that; this implementation is the empirical test.
"""

import torch
from torchdiffeq import odeint
from src.utils import interp1d, smooth_safe_divide
from src.odecore.functions_m3 import ODE_SOLVER, C_H0, solver_rhs, StepCapExceeded  # noqa: F401 (re-export)

# Learnable params: 7 ICs + Lambda_base + 5 unchanged epi rates +
# 1 recruitment climate-shape param (s_Lambda) + 1 mortality shape param (c_M)
# + 2 Gaussian-width shape params (a_Lambda, r_Lambda). The widths are learnable
# while the literature thresholds are not: a width cannot move where the response
# peaks, only how sharply it falls off.
M3_CLIMATE_LEARNABLE_ICS = ["Ms", "Me", "Mi", "Hs", "He", "Hi", "Hr"]

M3_CLIMATE_LEARNABLE_RATES = [
    "Lambda_base", "theta_m", "beta_m", "beta_h", "theta_h", "gamma_h",
    "s_Lambda", "c_M", "a_Lambda", "r_Lambda",
]

M3_CLIMATE_LEARNABLE_PARAMS = M3_CLIMATE_LEARNABLE_ICS + M3_CLIMATE_LEARNABLE_RATES  # 17

# Literature starting values of the climate parameters (falls
# back to the uniform exp(0)=1.0 default for any name not listed here).
# a_Lambda/r_Lambda start at their former fixed value (0.01), not 1.0 --
# 1.0 would put a*d^2 straight past ~104, where float32 exp(-x) underflows to 0, at
# cooler locations (e.g. Antioquia-like ~11.3C vs T_Lambda_max=27 gives
# d^2~246, so a=1.0 gives a*d^2~246, already dead on arrival). Starting at
# the value that was safe as a fixed constant keeps the same numerical
# floor while letting training move away from it if the data wants to.
# main.py's _build_forecaster starts every network from these values.
M3_CLIMATE_LEARNABLE_DEFAULTS = {
    "a_Lambda": 0.01,
    "r_Lambda": 0.01,
    # c_M is learnable, so this is a stable starting point rather than a literature
    # value. mu_m(T) = c_M*(T - 28)^2 + d_M, so a large c_M makes the ODE stiff at
    # cool locations: c_M = 1.0 gives mu_m ~ 118 per week at 17.2C. At 0.01 the
    # mortality stays well conditioned over the observed temperature range.
    "c_M": 0.01,
    # Lambda_base and the five epidemiological rates, as per-week values rather than
    # the uniform 1.0 fallback, which on a per-week axis is fast enough to collapse
    # the state to near zero within ~10 weeks and flatten the loss landscape.
    #
    # theta_h, beta_m, beta_h, theta_m, gamma_h and mu_m are Lizarralde-Bejarano
    # 2020 Table 3's fitted point estimates for this same model. They are per-capita
    # rates, so they carry over whatever scale the states are on. Lambda_base does
    # not: it is a recruitment source term (mosquitoes per week added to Ms), so its
    # published value is tied to their raw mosquito counts. It is set instead from
    # the equilibrium condition dMs/dt = 0, which gives Lambda_base = mu_m * Ms.
    "Lambda_base": 0.2,
    "theta_m": 0.580,
    "beta_m": 0.134,
    "beta_h": 1.717,
    "theta_h": 0.790,
    "gamma_h": 1.750,
}

# Fixed constants: mu_h from Lizarralde-Bejarano, plus the Abdelrazec-Gumel 2017
# literature thresholds (T_Lambda_max, R_Lambda, T_M_min, d_M). The thresholds are
# frozen: left learnable, plain MSE trades away a real late-season second wave for
# a smoother fit to the dominant first peak.
M3_CLIMATE_FIXED_DEFAULTS = {
    "mu_h": 0.0004,
    "T_Lambda_max": 27,
    "R_Lambda": 10,
    "T_M_min": 28,
    "d_M": 0.28,
}


def weekly_forcing_grid(weekly, T=52):
    """Time grid on which a weekly series is interpolated inside the solver.

    Week k (k = 1..T) covers the interval [k-1, k] of the integration time axis,
    so its value is placed at the week's midpoint k - 0.5. The first and last
    values are repeated at t = 0 and t = T, so the series is defined on the whole
    integration interval without extrapolation.

    weekly may be (T,) or (N, T) -- one series per batch row (each
    prefix has its own weather, observed up to the prefix, climatology after).

    Returns (t_grid, values): t_grid of length T + 2, values (..., T + 2).
    """
    weekly = torch.as_tensor(weekly)
    t_mid = torch.arange(T, dtype=weekly.dtype, device=weekly.device) + 0.5
    t_grid = torch.cat([t_mid.new_zeros(1), t_mid, t_mid.new_full((1,), float(T))])
    values = torch.cat([weekly[..., :1], weekly, weekly[..., -1:]], dim=-1)
    return t_grid, values


def m3_climate_batched_rhs(t, y, params, temperature_arr, rainfall_arr, t_grid):
    """Vectorized climate-forced Model 3 RHS.

    Args:
        t: scalar time (0..52 real weeks; week k is the interval [k-1, k]), required by torchdiffeq
        y: (N, 8) -- state [C_H, Ms, Me, Mi, Hs, He, Hi, Hr]
        params: (N, 17) -- [Ms,Me,Mi,Hs,He,Hi,Hr, Lambda_base,theta_m,
                            beta_m,beta_h,theta_h,gamma_h, s_Lambda,c_M,
                            a_Lambda,r_Lambda]
        temperature_arr, rainfall_arr: (T + 2,) or (N, T + 2) weekly climate series on t_grid
        t_grid: time points the climate series is sampled on (weekly_forcing_grid:
            week midpoints plus the two ends of the integration interval)

    Returns:
        dy: (N, 8)
    """
    C_H, Ms, Me, Mi, Hs, He, Hi, Hr = y.T
    Lambda_base = params[:, 7]; theta_m = params[:, 8]; beta_m = params[:, 9]
    beta_h = params[:, 10]; theta_h = params[:, 11]; gamma_h = params[:, 12]
    s_Lambda = params[:, 13]; c_M = params[:, 14]
    a_Lambda = params[:, 15]; r_Lambda = params[:, 16]

    fx = M3_CLIMATE_FIXED_DEFAULTS
    current_T = interp1d(t, t_grid, temperature_arr)
    current_R = interp1d(t, t_grid, rainfall_arr)

    # Recruitment Lambda(T,R) = Lambda_base * g(T) * h(R) -- same shape as
    # functions.py's oviposition term b = alpha_b * u_b(T) * v_b(R).
    g_T = torch.exp(-a_Lambda * (current_T - fx["T_Lambda_max"]) ** 2)
    num = (1 + s_Lambda) * torch.exp(-r_Lambda * (current_R - fx["R_Lambda"]) ** 2)
    denom = torch.exp(-r_Lambda * (current_R - fx["R_Lambda"]) ** 2) + s_Lambda
    h_R = smooth_safe_divide(num, denom)
    Lambda = Lambda_base * g_T * h_R

    # Adult mortality mu_m(T) -- identical quadratic form to functions.py's mu_M.
    mu_m = c_M * (current_T - fx["T_M_min"]) ** 2 + fx["d_M"]

    mu_h = fx["mu_h"]
    M = Ms + Me + Mi
    H = Hs + He + Hi + Hr
    Hi_f = smooth_safe_divide(Hi, H)
    Mi_f = smooth_safe_divide(Mi, M)

    return torch.stack([
        theta_h * He,
        Lambda - beta_m * Hi_f * Ms - mu_m * Ms,
        beta_m * Hi_f * Ms - (theta_m + mu_m) * Me,
        theta_m * Me - mu_m * Mi,
        mu_h * H - beta_h * Mi_f * Hs - mu_h * Hs,
        beta_h * Mi_f * Hs - (theta_h + mu_h) * He,
        theta_h * He - (gamma_h + mu_h) * Hi,
        gamma_h * Hi - mu_h * Hr,
    ], dim=1)


def integrate_m3_climate_batched(params, temperature_arr, rainfall_arr, T=52, stats=None, max_steps=None):
    """Integrate the climate-forced Model 3 ODE for a batch of parameter sets.

    Args:
        params: (N, 17) -- see m3_climate_batched_rhs for layout
        temperature_arr, rainfall_arr: (T,) weekly climate series for this window, shared by
            every row, or (N, T), one series per row
        T: number of time steps (52, matching the weekly OpenDengue window)
        stats: optional dict of solver counters (see functions_m3.solver_rhs)
        max_steps: optional per-solve step cap (see functions_m3.solver_rhs)

    Returns:
        cum: (N, T) -- cumulative incidence C_H(k) - C_H(0) at weeks k = 1..T
             (C_H(0) = C_H0 at week 0); diff(cum, prepend=0) is the weekly incidence
    """
    N, dev = params.shape[0], params.device
    y0 = torch.zeros(N, 8, device=dev)
    y0[:, 0] = C_H0
    y0[:, 1:8] = params[:, 0:7]
    # One grid point per week, t = 0..T, matching functions_m3.py: every rate
    # constant, including the fixed d_M and mu_h, is per week, as their literature
    # sources specify. The initial state sits at week 0 and the weekly weather is
    # placed at mid-week (see weekly_forcing_grid).
    t = torch.linspace(0, T, T + 1, device=dev, dtype=params.dtype)
    t_grid, temperature_arr = weekly_forcing_grid(
        torch.as_tensor(temperature_arr, dtype=params.dtype, device=dev), T)
    _, rainfall_arr = weekly_forcing_grid(
        torch.as_tensor(rainfall_arr, dtype=params.dtype, device=dev), T)
    # Adaptive dopri5, same tolerances as functions_m3.py: rtol=1e-5 keeps ~2e-5
    # relative accuracy at the coldest location, where rtol=1e-3 would lose an order
    # of magnitude. A stiff parameter set (large mu_m) makes dopri5 take many small
    # steps rather than diverging.
    sol = odeint(
        solver_rhs(lambda t, y: m3_climate_batched_rhs(t, y, params, temperature_arr, rainfall_arr, t_grid), stats, max_steps),
        y0, t, **ODE_SOLVER,
    )

    return (sol[1:, :, 0] - sol[0, :, 0]).T  # (N, T) cumulative incidence at weeks 1..T
