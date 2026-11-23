function run_allwindows(dirname, nworkers, outdir, fdstep, odertol, fdtype)
% Run bench_multistart (100 starts, tol 1e-10, 2000 iterations) on every bench_*.mat in
% dirname (written by scripts/export_matlab_allwindows.py), writing ms_<tag>.mat to outdir
% (default: dirname). Skips tags whose output already exists, so an interrupted run can be
% restarted. One parallel pool is reused across all files. Files run in name order, so
% every climate file runs before every plain one.
%   run_allwindows('../results/analysis/python_vs_matlab/transform-the-response/allwindows')      % step 1e-4, forward, RelTol 1e-5
%   run_allwindows('../results/analysis/python_vs_matlab/transform-the-response/allwindows', 4, ...
%                  '../results/analysis/python_vs_matlab/transform-the-response/allwindows_rtol1e-8_central', 1e-4, 1e-8, 'central')
if nargin < 2 || isempty(nworkers), nworkers = 4;        end
if nargin < 3 || isempty(outdir),   outdir   = dirname;  end
if nargin < 4, fdstep  = 1e-4;      end
if nargin < 5, odertol = 1e-5;      end
if nargin < 6, fdtype  = 'forward'; end
if ~isfolder(outdir), mkdir(outdir); end
files = dir(fullfile(dirname, 'bench_*.mat'));
fprintf('%d bench files in %s -> %s (FD %s step %g, search RelTol %g)\n', ...
        numel(files), dirname, outdir, fdtype, fdstep, odertol);
tAll = tic;
for i = 1:numel(files)
    tag = erase(erase(files(i).name, 'bench_'), '.mat');
    out = fullfile(outdir, ['ms_' tag '.mat']);
    if isfile(out), fprintf('[%d/%d] %s exists, skipped\n', i, numel(files), tag); continue; end
    fprintf('\n[%d/%d] %s  (%s)\n', i, numel(files), tag, char(datetime('now')));
    try
        bench_multistart(fullfile(dirname, files(i).name), out, 100, 1e-10, 2000, nworkers, ...
                         fdstep, odertol, fdtype);
    catch ME
        fprintf('FAILED %s: %s\n', tag, ME.message);
    end
end
fprintf('\nall done in %.0f s\n', toc(tAll));
end
