function bench_multistart(datafile, outfile, nstarts, lstol, maxnfev, nworkers, fdstep, odertol, fdtype)
% Lizarralde-style multistart on the SAME starts, box and target as the Python run
% (scripts/multistart_lhs.py), plain or climate-forced model (from the .mat's `model`).
% Needs: Optimization Toolbox (lsqcurvefit); Parallel Computing Toolbox if nworkers > 1.
% The Latin-hypercube starts are imported from Python so both sides run identical points.
%
%   bench_multistart('../results/analysis/python_vs_matlab/transform-the-response/bench_plain.mat', ...
%                    '../results/analysis/python_vs_matlab/transform-the-response/ms_matlab_plain.mat', 100, 1e-10, 2000, 4)
%   (step 1e-4; add a 7th argument [] for MATLAB's default finite-difference step)
%
% Matching the Python settings (2026-11-07):
%   lstol   -> FunctionTolerance / StepTolerance / OptimalityTolerance  (Python xtol/ftol/gtol)
%   maxnfev -> MaxIterations = maxnfev and MaxFunctionEvaluations = maxnfev * (n + 1):
%              Python's max_nfev counts residual evaluations (~1 per trust-region
%              iteration, its Jacobian is autograd); lsqcurvefit's funcCount also counts the
%              n finite-difference probes per Jacobian, so the same iteration budget needs
%              n + 1 times the count.
%   nworkers -> parpool size; each worker is single-threaded, like Python's
%              torch.set_num_threads(1) workers.
% (Before 2026-11-07 the signature was bench_multistart(nstarts, lstol, maxfev), loading
% bench_data.mat, plain only, serial, MaxFunctionEvaluations = maxfev.)
if nargin < 3, nstarts  = 100;   end
if nargin < 4, lstol    = 1e-10; end
if nargin < 5, maxnfev  = 2000;  end
if nargin < 6, nworkers = 4;     end
% fdstep -> FiniteDifferenceStepSize (relative step of the forward-difference Jacobian on
%           z = log theta). Default 1e-4 since 2026-11-07: MATLAB's own default sqrt(eps)
%           ~ 1.5e-8 is far below ode45's RelTol 1e-5, so its Jacobian is mostly solver
%           noise (climate: 59/100 starts hit the iteration cap, best MSE 2.24 vs 0.047 at
%           1e-4). Pass [] explicitly to get MATLAB's default (the *_fddefault results).
if nargin < 7, fdstep   = 1e-4;  end
% odertol -> ode45 RelTol DURING THE SEARCH (AbsTol = odertol * 1e-2, the project ratio).
%            Default 1e-5 = the project tolerance. Every reported MSE and the agreement
%            check use the project tolerance 1e-5 / 1e-7 regardless.
% fdtype  -> FiniteDifferenceType, 'forward' (default, n extra solves per Jacobian) or
%            'central' (2n). 2026-11-07: at RelTol 1e-5 the forward Jacobian of the
%            climate model is off by 110-410 % (median column) at the stopping points and
%            every start stalls (exit flag 2); RelTol 1e-8 + central + step 1e-4 gives
%            0.2-0.35 %.
if nargin < 8 || isempty(odertol), odertol = 1e-5;      end
if nargin < 9 || isempty(fdtype),  fdtype  = 'forward'; end

D  = load(datafile);
model = strtrim(D.model);
% loss (2026-11-20), from the exporter's .mat (absent in older files = transform-the-response):
%   transform-the-response  residual = ODE incidence - y           (y = log1p(cases))
%   transform-both-sides    residual = log1p(max(incidence, 0)) - y (main.py:_in_target_space)
loss = 'transform-the-response';
if isfield(D, 'loss'), loss = strtrim(D.loss); end
switch loss
    case 'transform-the-response', tspace = @(p) p;
    case 'transform-both-sides',   tspace = @(p) log1p(max(p, 0));
    otherwise, error('unknown loss %s', loss);
end
y  = D.y(:);  T = double(D.T);  t = double(D.t);
zlo = D.zlo(:);  zhi = D.zhi(:);
npar = numel(zlo);
nstarts = min(nstarts, size(D.z0s, 1));
if strcmp(model, 'climate')
    temp = D.temp(:); rain = D.rain(:);
    incfun = @(p) m3_climate_inc(p, T, temp, rain);                        % project tolerance
    searchfun = @(p) m3_climate_inc(p, T, temp, rain, odertol, odertol * 1e-2);
else
    incfun = @(p) m3_inc(p, T);
    searchfun = @(p) m3_inc(p, T, odertol, odertol * 1e-2);
end

% ---- agreement check against Python before timing anything (signal weeks + MSE)
if ~isempty(D.theta_best)
    ref = D.inc_best(:);  inc = incfun(D.theta_best(:));  lbl = 'theta_best';
else
    ref = D.inc_ref(:);   inc = incfun(D.theta_ref(:));   lbl = 'theta_ref';
end
big  = abs(ref) > 1e-3 * max(abs(ref));
rd   = max(abs(inc(big) - ref(big)) ./ abs(ref(big)));
dmse = abs(mean((inc - y).^2) - mean((ref - y).^2));
fprintf('%s agreement at %s: max|rel| on signal weeks %.3e, dMSE %.2e\n', model, lbl, rd, dmse);
if rd > 1e-2 || dmse > 1e-3
    warning('ode45 and torchdiffeq disagree -- fix the port before benchmarking');
end

opts = optimoptions('lsqcurvefit', ...
    'Algorithm', 'trust-region-reflective', ...
    'MaxIterations', maxnfev, ...
    'MaxFunctionEvaluations', maxnfev * (npar * (1 + strcmp(fdtype, 'central')) + 1), ...
    'FiniteDifferenceType', fdtype, ...
    'FunctionTolerance', lstol, 'StepTolerance', lstol, 'OptimalityTolerance', lstol, ...
    'Display', 'off');
if ~isempty(fdstep)
    opts = optimoptions(opts, 'FiniteDifferenceStepSize', fdstep);
else
    fdstep = sqrt(eps);   % recorded value of MATLAB's default
end

xdata = (1:t)';
ydata = y(1:t);
z0s = D.z0s;

if nworkers > 1
    pool = gcp('nocreate');
    if isempty(pool) || pool.NumWorkers ~= nworkers
        delete(pool); parpool('Processes', nworkers);
    end
end

mse = nan(nstarts, 1); mse_prefix = nan(nstarts, 1); secs = nan(nstarts, 1);
nfev = nan(nstarts, 1); iters = nan(nstarts, 1); flag = nan(nstarts, 1);
thetas = nan(nstarts, npar); errs = strings(nstarts, 1);
fprintf('\n%s, loss %s: %d starts, tol %g, MaxIterations %d, MaxFunctionEvaluations %d, %d workers, FD %s step %g, search RelTol %g\n', ...
        model, loss, nstarts, lstol, maxnfev, opts.MaxFunctionEvaluations, nworkers, fdtype, fdstep, odertol);
tAll = tic;
parfor (k = 1:nstarts, max(nworkers, 0) * (nworkers > 1))
    tk = tic;
    try
        model_k = @(z, ~) tspace(local_pred(z, searchfun, t));
        [z, resnorm, ~, ef, out] = lsqcurvefit(model_k, z0s(k, :)', xdata, ydata, zlo, zhi, opts);
        nfev(k) = out.funcCount; iters(k) = out.iterations; flag(k) = ef;
        thetas(k, :) = exp(z(:))';
        pred = tspace(incfun(exp(z)));           % whole window, project tolerance, target space
        mse(k) = mean((pred - y).^2);
        mse_prefix(k) = mean((pred(1:t) - y(1:t)).^2);   % = resnorm / t when odertol = 1e-5
    catch ME
        errs(k) = string(ME.message);
    end
    secs(k) = toc(tk);
end
wall = toc(tAll);

fprintf('\n=== MATLAB result (%s)\n', model);
fprintf('converged      %d/%d\n', sum(~isnan(mse)), nstarts);
fprintf('wall           %.0f s, summed per-start %.0f s\n', wall, sum(secs));
fprintf('median/start   %.2f s   (median funcCount %.0f, iterations %.0f)\n', ...
        median(secs, 'omitnan'), median(nfev, 'omitnan'), median(iters, 'omitnan'));
fprintf('best MSE       %.6f\n', min(mse, [], 'omitnan'));
fprintf('median MSE     %.6f\n', median(mse, 'omitnan'));
save(outfile, 'mse', 'mse_prefix', 'secs', 'nfev', 'iters', 'flag', 'thetas', 'errs', ...
     'wall', 'nstarts', 'lstol', 'maxnfev', 'nworkers', 'model', 'fdstep', 'odertol', 'fdtype', 'loss');
fprintf('wrote %s\n', outfile);
end

function pred = local_pred(z, incfun, t)
pred = incfun(exp(z(:)));
pred = pred(1:t);
end
