function [inc, nfe] = m3_climate_inc(p, T, temp, rain, rtol, atol)
% Weekly incidence for weeks 1..T of the climate-forced model. Mirrors
% integrate_m3_climate_batched (functions_m3_climate.py:222): grid 0:T, C_H(0) = 0.01,
% states 2..8 seeded from p(1:7), weekly weather on weekly_forcing_grid (week k at its
% midpoint k - 0.5, first/last value repeated at t = 0 and t = T), incidence = diff of the
% cumulative with prepend 0. nfe = RHS evaluations.
if nargin < 5, rtol = 1e-5; end
if nargin < 6, atol = 1e-7; end
temp = temp(:); rain = rain(:);
tgrid = [0; (0:T-1)' + 0.5; T];          % weekly_forcing_grid, functions_m3_climate.py:147
Tv = [temp(1); temp(1:T); temp(T)];
Rv = [rain(1); rain(1:T); rain(T)];
y0 = zeros(8, 1);
y0(1) = 0.01;                            % C_H0
y0(2:8) = p(1:7);
opts = odeset('RelTol', rtol, 'AbsTol', atol, 'Stats', 'off');
sol = ode45(@(t, y) m3_climate_rhs(t, y, p, tgrid, Tv, Rv), [0 T], y0, opts);
Y = deval(sol, 0:T);
cum = Y(1, 2:end)' - Y(1, 1);
inc = diff([0; cum]);
nfe = sol.stats.nfevals;
end
