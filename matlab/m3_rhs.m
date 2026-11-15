function dy = m3_rhs(~, y, p)
% Plain Model 3 RHS, ported from src/odecore/functions_m3.py (m3_batched_rhs).
% y = [C_H, Ms, Me, Mi, Hs, He, Hi, Hr]
% p = [Ms0,Me0,Mi0,Hs0,He0,Hi0,Hr0, Lambda,mu_m,theta_m,beta_m,theta_h,beta_h,gamma_h]
Ms = y(2); Me = y(3); Mi = y(4); Hs = y(5); He = y(6); Hi = y(7); Hr = y(8);
L = p(8); mum = p(9); thm = p(10); bm = p(11); thh = p(12); bh = p(13); gh = p(14);
muh = 0.0004;                      % M3_FIXED_DEFAULTS['mu_h'], functions_m3.py:39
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

function v = ssd(n, d)
% smooth_safe_divide, src/utils/math.py:17 -- NOT n/d:
%   scale = hypot(d, eps); v = (n/scale)*(d/scale) = n*d/(d^2 + eps^2)
e = 1e-6;
s = hypot(d, e);
v = (n / s) * (d / s);
end
