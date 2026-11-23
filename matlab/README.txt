MATLAB vs Python: ODE solver and multistart
============================================
Requires: MATLAB with the Optimization Toolbox (lsqcurvefit; ode45 is core MATLAB) and,
for nworkers > 1, the Parallel Computing Toolbox. No Statistics Toolbox needed -- the
Latin-hypercube start points come from Python so both sides optimize the identical starts.

Files here:
  m3_rhs.m / m3_inc.m                  port of src/odecore/functions_m3.py (plain model)
  m3_climate_rhs.m / m3_climate_inc.m  port of src/odecore/functions_m3_climate.py (2026-11-07):
                                       climate response, weekly_forcing_grid, and interp1d /
                                       smooth_safe_divide from src/utils/math.py
  bench_solver.m                       solver-only benchmark over a set of parameter vectors
  bench_multistart.m                   lsqcurvefit multistart driver (plain or climate, parfor)
  verify_port.m                        old plain-only port check (bench_data.mat)
Both *_inc.m return (weekly incidence, RHS evaluations).

Current comparison (2026-11-07): MYS/NATIONAL/2016-11-14, full window, the multistart
sweep's published-rates box (--bounds lizarralde --widen 1 --widen-band 100), 100 LHS
starts, seed 42. Outputs in results/analysis/python_vs_matlab/transform-the-response/.

From the repository root (conda env `ode`), per model in {plain, climate}:
  1) export the window, box, starts, weather and the solver test vectors
       python -m scripts.export_for_matlab --model plain --bounds lizarralde --widen 1 \
           --widen-band 100 --seed 42 --starts 100 --iso MYS --admin1 NATIONAL \
           --window 2016-11-14 --scale admin0 \
           --ref-json results/analysis/multistart/transform-the-response/pubrates_allwindows/ms_plain_pubrates_band100_100_MYS_NATIONAL_2016-11-14.json \
           --out results/analysis/python_vs_matlab/transform-the-response/bench_plain.mat
     (climate: --model climate and the pubrates_allwindows_climate/..._full.json reference)

  2) solver only: in matlab/,
       matlab -singleCompThread -batch "bench_solver('../results/analysis/python_vs_matlab/transform-the-response/bench_plain.mat','../results/analysis/python_vs_matlab/transform-the-response/solver_matlab_plain.mat')"
     then from the repository root
       python -m scripts.compare_python_matlab --stage solver --model plain climate

  3) full multistart, 4 workers each side:
       python -m scripts.multistart_lhs --model plain --bounds lizarralde --widen 1 \
           --widen-band 100 --starts 100 --seed 42 --max-nfev 2000 --max-steps 2000 \
           --workers 4 --iso MYS --admin1 NATIONAL --window 2016-11-14 --scale admin0 \
           --out results/analysis/python_vs_matlab/transform-the-response/ms_python_plain.json
     in matlab/
       matlab -batch "bench_multistart('../results/analysis/python_vs_matlab/transform-the-response/bench_plain.mat','../results/analysis/python_vs_matlab/transform-the-response/ms_matlab_plain.mat',100,1e-10,2000,4)"
     then from the repository root
       python -m scripts.compare_python_matlab --stage multistart --model plain climate

Matched on both sides: model, target, time grid, C_H(0), weather, box, start points,
solver tolerances (RelTol 1e-5, AbsTol 1e-7), least-squares tolerances (1e-10), iteration
budget (2000), trust-region-reflective algorithm, Dormand-Prince 4(5) integrator, 4
single-threaded workers. Differs by necessity:
  - Precision: Python float32 (as every fit in the project), MATLAB float64.
  - Jacobian: Python exact autograd (~4 forward solves); lsqcurvefit finite differences
    (n extra solves per Jacobian), which is what Lizarralde did. Hence funcCount is not
    comparable to Python's nfev; MaxFunctionEvaluations is set to 2000 * (n + 1).
  - Step cap: Python aborts a solve past --max-steps 2000 and substitutes a flat residual;
    ode45 has no equivalent.

Earlier benchmark (2026-11-01, old wide x100 box, seed 11, plain, serial, tol 1e-6):
one forward solve 0.0116 s (MATLAB) vs 1.132 s (Python) = 97.2x; 100 starts 403 s vs
16,802 s CPU = 41.7x. Its call was bench_multistart(nstarts, lstol, maxfev) on
bench_data.mat; the driver now takes (datafile, outfile, nstarts, lstol, maxnfev, nworkers).

Finite-difference step (2026-11-07): bench_multistart's 7th argument is the relative
FiniteDifferenceStepSize; its default is 1e-4. MATLAB's own default sqrt(eps) ~ 1.5e-8 is
far below ode45's RelTol 1e-5, so its Jacobian is mostly solver noise (climate: best MSE
2.24 vs 0.047 at 1e-4). ms_matlab_{model}.mat / multistart_{model}.csv /
summary_multistart.csv are the 1e-4 runs; the first runs, at MATLAB's default step, are
the *_fddefault files. To reproduce those, pass [] and a tag:
  matlab -batch "bench_multistart('../results/analysis/python_vs_matlab/transform-the-response/bench_climate.mat','../results/analysis/python_vs_matlab/transform-the-response/ms_matlab_climate_fddefault.mat',100,1e-10,2000,4,[])"
  python -m scripts.compare_python_matlab --stage multistart --model plain climate --matlab-tag _fddefault
Logs: run_multistart.log (Python runs and the default-step MATLAB runs),
run_multistart_matlab_fd1e-4.log (the 1e-4 MATLAB runs).

All windows (2026-11-07): every window x prefix x model, step 1e-4, against the Python sweep
(results/analysis/multistart/transform-the-response/pubrates_allwindows{,_climate}/). From the repository root:
  python -m scripts.export_matlab_allwindows        # 160 bench_*.mat
  (cd matlab && matlab -batch "run_allwindows('../results/analysis/python_vs_matlab/transform-the-response/allwindows')")
  python -m scripts.summarize_matlab_allwindows     # allwindows/summary_allwindows.csv
