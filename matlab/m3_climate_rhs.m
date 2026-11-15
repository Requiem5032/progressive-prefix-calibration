function dy = m3_climate_rhs(t, y, p, tgrid, Tv, Rv)
% Climate-forced Model 3 RHS, ported from src/odecore/functions_m3_climate.py
% (m3_climate_batched_rhs).
% y = [C_H, Ms, Me, Mi, Hs, He, Hi, Hr]
% p = [Ms0,Me0,Mi0,Hs0,He0,Hi0,Hr0, Lambda_base,theta_m,beta_m,beta_h,theta_h,gamma_h,
%      s_Lambda,c_M,a_Lambda,r_Lambda]                     (17, M3_CLIMATE_LEARNABLE_PARAMS)
% tgrid, Tv, Rv: weather on the weekly_forcing_grid (week midpoints plus both ends),
% from m3_climate_inc.m.
Ms = y(2); Me = y(3); Mi = y(4); Hs = y(5); He = y(6); Hi = y(7); Hr = y(8);
Lb = p(8); thm = p(9); bm = p(10); bh = p(11); thh = p(12); gh = p(13);
sL = p(14); cM = p(15); aL = p(16); rL = p(17);
% M3_CLIMATE_FIXED_DEFAULTS, functions_m3_climate.py:138
muh = 0.0004; TLmax = 27; RL = 10; TMmin = 28; dM = 0.28;

Tc = interp_py(t, tgrid, Tv);
Rc = interp_py(t, tgrid, Rv);

gT = exp(-aL * (Tc - TLmax)^2);
eR = exp(-rL * (Rc - RL)^2);
hR = ssd((1 + sL) * eR, eR + sL);
L = Lb * gT * hR;
mum = cM * (Tc - TMmin)^2 + dM;

M = Ms + Me + Mi;  H = Hs + He + Hi + Hr;
Hi_f = ssd(Hi, H);  Mi_f = ssd(Mi, M);
dy = [ thh * He;
       L - bm * Hi_f * Ms - mum * Ms;
       bm * Hi_f * Ms - (thm + mum) * Me;
       thm * Me - mum * Mi;
       muh * H - bh * Mi_f * Hs - muh * Hs;
       bh * Mi_f * Hs - (thh + muh) * He;
       thh * He - (gh + muh) * Hi;
       gh * Hi - muh * Hr ];
end

function v = interp_py(x, xp, fp)
% src/utils/math.py:4 interp1d: idx = searchsorted(xp, x) - 1 (left side), clamped to
% [0, len-2]; the weight uses smooth_safe_divide, not a plain division.
k = sum(xp < x);                       % = searchsorted-left, i.e. Python idx + 1
k = min(max(k, 1), numel(xp) - 1);     % 1-based, clamped like idx.clamp(0, len-2)
x0 = xp(k); x1 = xp(k + 1);
w = ssd(x - x0, x1 - x0);
v = fp(k) + w * (fp(k + 1) - fp(k));
end

function v = ssd(n, d)
% smooth_safe_divide, src/utils/math.py:17: n*d/(d^2 + eps^2), eps = 1e-6
e = 1e-6;
s = hypot(d, e);
v = (n / s) * (d / s);
end
