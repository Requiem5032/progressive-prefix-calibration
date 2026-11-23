function bench_solver(datafile, outfile, nrep)
% ODE-solver-only comparison (2026-11-07): solve every row of theta_test with ode45
% (float64, RelTol 1e-5, AbsTol 1e-7 -- the project tolerances) and save the weekly
% incidence, the RHS-evaluation count and the median wall time of nrep repeats.
% Run single-threaded (matlab -singleCompThread) so it matches the Python side, which
% runs with torch.set_num_threads(1).
%   bench_solver('../results/analysis/python_vs_matlab/transform-the-response/bench_plain.mat', ...
%                '../results/analysis/python_vs_matlab/transform-the-response/solver_matlab_plain.mat')
if nargin < 3, nrep = 3; end
D = load(datafile);
model = strtrim(D.model);
T = double(D.T);
TH = D.theta_test;
n = size(TH, 1);
inc = nan(n, T); nfe = nan(n, 1); secs = nan(n, 1); ok = false(n, 1); err = strings(n, 1);
solve = @(p) m3_inc(p, T);
if strcmp(model, 'climate')
    solve = @(p) m3_climate_inc(p, T, D.temp, D.rain);
end
solve(TH(1, :)');                      % warm-up: JIT and file cache, not timed
for k = 1:n
    p = TH(k, :)';
    try
        tt = nan(nrep, 1);
        for r = 1:nrep
            tk = tic; [x, f] = solve(p); tt(r) = toc(tk);
        end
        inc(k, :) = x'; nfe(k) = f; secs(k) = median(tt); ok(k) = true;
    catch ME
        err(k) = string(ME.message);
    end
    if mod(k, 20) == 0, fprintf('  %d/%d\n', k, n); end
end
cpu = feature('numcores');
save(outfile, 'inc', 'nfe', 'secs', 'ok', 'err', 'nrep', 'model', 'cpu');
fprintf('%s: %d/%d solved, median %.4f s/solve, median nfe %d -> %s\n', ...
        model, sum(ok), n, median(secs, 'omitnan'), median(nfe, 'omitnan'), outfile);
end
