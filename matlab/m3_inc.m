function [inc, nfe] = m3_inc(p, T, rtol, atol)
% Weekly incidence for weeks 1..T. Mirrors integrate_m3_batched
% (functions_m3.py:157): grid linspace(0,T,T+1), C_H(0)=0.01, states 2..8
% seeded from p(1:7); weekly incidence is diff of cumulative with prepend 0.
% nfe (2026-11-07) = RHS evaluations. The solution structure + deval gives the same
% values as passing tspan = 0:T (same steps, same ntrp45 interpolant).
if nargin < 3, rtol = 1e-5; end
if nargin < 4, atol = 1e-7; end
y0 = zeros(8, 1);
y0(1) = 0.01;                       % C_H0, functions_m3.py:46
y0(2:8) = p(1:7);
opts = odeset('RelTol', rtol, 'AbsTol', atol);
sol = ode45(@(t, y) m3_rhs(t, y, p), [0 T], y0, opts);
Y = deval(sol, 0:T);
cum = Y(1, 2:end)' - Y(1, 1);
inc = diff([0; cum(:)]);
nfe = sol.stats.nfevals;
end
