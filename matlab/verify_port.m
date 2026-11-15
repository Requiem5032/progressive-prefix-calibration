D = load('bench_data.mat');
T = double(D.T); y = D.y(:);
function report(name, inc, ref, y)
    ad = max(abs(inc - ref));
    sc = max(abs(ref));
    big = abs(ref) > 1e-3 * sc;                 % weeks that carry signal
    rd = max(abs(inc(big) - ref(big)) ./ abs(ref(big)));
    fprintf('%-12s max|abs diff| %.3e   max|rel diff| on signal weeks %.3e\n', name, ad, rd);
    fprintf('%-12s MSE MATLAB %.6f  Python %.6f  (diff %.2e)\n', '', ...
            mean((inc - y).^2), mean((ref - y).^2), abs(mean((inc-y).^2) - mean((ref-y).^2)));
end
tic; inc = m3_inc(D.theta_ref(:), T); e1 = toc;
report('theta_ref', inc, D.inc_ref(:), y);
fprintf('             one ode45 solve %.4f s\n\n', e1);
if ~isempty(D.theta_best)
    tic; incb = m3_inc(D.theta_best(:), T); e2 = toc;
    report('theta_best', incb, D.inc_best(:), y);
    fprintf('             one ode45 solve %.4f s\n', e2);
    fprintf('\nPython reference for the same solve: 1.132 s (torchdiffeq, float32)\n');
    fprintf('speedup on one forward solve: %.1fx\n', 1.132 / e2);
end
