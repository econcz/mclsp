function test_mclsp()
%TEST_MCLSP Tests of mclsp: reference fits of pyclsp 5.0.0 (alpha = 1;
%   alpha < 1 with the Optimization Toolbox), the AP (TM) problem, bounds,
%   slack signs, refits, scaling, the solvers, errors, corr, ttest and
%   cv_alpha. Without the toolbox (e.g. GNU Octave), the alpha < 1 tests
%   are skipped and alpha = 1 uses the dual Newton retry.
addpath(fileparts(fileparts(mfilename('fullpath'))));
warning('off', 'mclsp:warn');
n = 0; fails = {};
    function check(cond, name)
        n = n + 1;
        if ~cond, fails{end + 1} = name; end
    end
    function ok = throws(f)
        ok = false;
        try, f(); catch err, ok = strncmp(err.identifier, 'mclsp:', 6); end
    end
rel = @(a, b) max([abs(a(:) - b(:)) ./ (1 + abs(b(:))); 0]);

% pyclsp 5.0.0 reference fits (alpha = 1)
m = clsp('C', [-0.541488116538265 0.3111736661145095; -0.2742882980112428 0.316059003159224], ...
         'M', [1.3192331161544577 -0.1225495063083302; -1.0135762770076437 2.3962777896923093; 0.14657825374592434 1.6827649096904114; -1.415636492287258 0.8840811005118082], ...
         'b', [-1.7848317550135242, -1.392425411969428, 1.3071325158552192, -1.0991415606307162, -2.078481814664576, 0.8294750821445186], ...
         'scale', true, 'r', 3);
check(rel(m.z, [1.5249405995200183, -3.082184151128515, -1.082339769272184, -7.832271479979495, -2.8845863899145083, -5.713137399705218]) < 1e-7, 'gen_000 z');
check(strcmp(m.status.solver, 'none (anchor feasible)'), 'gen_000 solver');
m = clsp('C', [-0.4629798158455687 1.55165900937548], ...
         'M', [1.0182136149699057 -1.508473205662322; -0.3927616334887533 1.7046601244650605; 0.706766784195091 -0.09288693888702661; 0.3459298542761907 -0.2386930462623588], ...
         'b', [2.9646491226899925, -2.6139766131218867, -2.81362059394886, 1.2893066301469231, -0.3719827460250171], ...
         'bounds', [0 Inf; -0.5 2], 'scale', true);
check(rel(m.z, [0.0, 0.4854595414985728]) < 1e-7, 'gen_003 z');
check(abs(m.rho - 4.8513084270928015) < 1e-7, 'gen_003 rho');
check(strcmp(m.status.final, 'optimal'), 'gen_003 final');
m = clsp('problem', 'ap', 'm', 4, 'p', 5, 'b', [7.804950074069611, 13.381680804518046, 16.860504454162797, 11.765393748094503, 7.025837330690679, 14.786876897792258, 6.311146315922695, 11.64737319365107, 10.041295342788256, 1.078411564657491, 4.210668072368682, 1.5470791102248755], ...
         'M', full(sparse([1 2 3], [18 7 6], 1, 3, 20)), 'bounds', [0 Inf]);
check(rel(reshape(m.x.', [], 1), [0.9183988447128233, 2.617549046365419, 0.7677711318674025, 1.9513752569198444, 1.5498557942041413, 1.5470791102248798, 4.210668072368687, 1.8860816115117698, 3.0696857365642125, 2.668166273848509, 2.7295097207314614, 4.4286599223840515, 2.5788820078860395, 3.762486132938481, 3.3609666702227776, 1.8308496550215243, 3.529999856674115, 1.078411564657491, 2.8638260672285445, 2.4623066045128414]) < 1e-7, 'ap_152 x');
m = clsp('C', [1 2 3; 2 4 6], 'b', [1 2]);              % rank 1
check(m.rank == 1 && all(isfinite(m.z)), 'rank-deficient C');
m = clsp('C', [-1.2874519260819193 -0.4693462120951304; 1.4333639086653684 0.6314292813621819], ...
         'S', [-1 0; 0 -1], 'b', [-1.0278189146352303, 2.3891454320310026], 'slack_sign', true);
check(rel(m.z, [-3.3692723367065502, 11.432062165945576, 0.0, 0.0]) < 1e-7, 'gen_014 z');

% AP (TM) table with x >= 0
m = clsp('problem', 'ap', 'm', 3, 'p', 3, 'b', [6 5 6 3 6 8], 'bounds', [0 Inf]);
check(max(abs(m.x(:) - reshape([10 19 25; 7 16 22; 10 19 25] / 9, [], 1))) < 1e-12, 'AP x');
check(isequal(size(m.x), [3 3]) && m.rank == 5, 'AP shape and rank');
g = clsp('problem', 'ap', 'm', 4, 'p', 4, 'i', 2, 'j', 2, 'b', [10 6 7 9]);
check(abs(sum(sum(g.x(1:2, :))) - 10) < 1e-10, 'grouped totals');

% Step 2: quadprog (alpha > 0), linprog (alpha = 0), the dual Newton retry
toolbox = exist('quadprog', 'file') == 2 && exist('optimoptions') ~= 0;  %#ok<EXIST>
m = clsp('C', [1 2], 'b', 5, 'bounds', [0 0.5; 0 Inf]);
check(max(abs(m.z - [0.5; 2.25])) < 1e-9, 'alpha = 1 z');
if toolbox
    check(strcmp(m.status.solver, 'QUADPROG') && islogical(m.status.polish), ...
          'alpha = 1 solver');
else
    check(strcmp(m.status.solver, 'DUAL NEWTON'), 'alpha = 1 without toolbox');
end
d = clsp('C', [1 2], 'b', 5, 'bounds', [0 0.5; 0 Inf], 'solver', 'dual newton');
check(max(abs(d.z - [0.5; 2.25])) < 1e-12 && strcmp(d.status.solver, ...
      'DUAL NEWTON'), 'dual newton solver');
if toolbox
    for a = [0 0.5]
        e2 = clsp('C', [1 2], 'b', 5, 'bounds', [0 0.5; 0 Inf], 'alpha', a);
        check(strcmp(e2.status.final, 'optimal') && ...
              abs([1 2] * e2.z - 5) < 1e-7 && e2.alpha == a, ...
              sprintf('alpha = %g', a));
    end
    % pyclsp 5.0.0 references with alpha < 1
    g2 = clsp('C', [-1.1287545673866102 -1.4155916989720858 -0.35813732303804224 -0.3385474746729271; -0.8354710354086002 0.08262577586330229 -0.7493867721708402 -1.0489139164901355], ...
              'M', [0.9173984891223473 -0.3073783776008676 2.2167595708299883 -0.2470491518255333; 0.6127442705887013 0.7212122043556066 -0.04325298328701366 -0.936511384889877; -0.012619542734475138 -0.3791903226001086 -0.6477890837472091 0.020956412543703035; 0.1832677549839632 -0.7435825960728719 -1.0086312794205534 0.631497040158081], ...
              'b', [-1.434571426082291, -3.1540645632826405, 0.4921403966785788, 6.131138242270975, 3.1283915540211167, -0.5756915220433151], ...
              'alpha', 0, 'bounds', [-1 1]);
    check(abs(g2.rho - 6.330611238970593) < 1e-7 && ...
          abs(g2.residual - 6.3306112389706515) < 1e-6, 'gen_002 (Lasso)');
    g7 = clsp('C', [0.22547748760258682 -1.1680275394334536 0.5334373679195603 0.8631295987431113 0.388815352147829], ...
              'M', [2.2543596468708267 1.4983143660990361 -0.7590643816942804 1.4675344765972647 1.6000744720386124], ...
              'b', [4.446303442400046, -5.442430244725395], 'alpha', 0.5, ...
              'bounds', [-1 1], 'r', 3);
    check(rel(g7.z, [0.9999999990803684, -1.0, 1.0, 1.0, 0.9999999999182703, -8.507020090149892]) < 1e-6, 'gen_007 (Elastic Net)');
end
f = clsp('C', [1 2], 'b', 5, 'final', false);
check(strcmp(f.status.final, 'skipped') && isnan(f.rho), 'final = false');
e = clsp('C', zeros(0, 3), 'M', zeros(0, 3), 'b', zeros(0, 1), 'bounds', [1 2]);
check(isequal(e.z, [1; 1; 1]), 'empty design');

% refits, r > 1, Z and scaling
C = [1 2 0.5; 0 1 1]; M = [1 1 1; 2 0 1];
m = clsp('C', C, 'M', M, 'b', [3 2 2.5 2]);
m = clsp_solve(m, 'b', [1 1 1 1]);
n1 = clsp('C', C, 'M', M, 'b', [1 1 1 1]);
check(rel(m.z, n1.z) < 1e-12, 'refit with a new b');
z = clsp('C', C, 'M', M, 'b', [3 2 2.5 2], 'Z', diag([1 1 0]));
check(z.z(3) == 0, 'Z mask');
a = clsp('C', C, 'M', M, 'b', [3 2 2.5 2], 'bounds', [0 Inf], 'scale', true);
b = clsp('C', 1e6 * C, 'M', 1e6 * M, 'b', 1e6 * [3 2 2.5 2], 'bounds', [0 Inf], 'scale', true);
check(rel(a.z, b.z) < 1e-7, 'scale invariance');

% errors
check(throws(@() clsp('problem', 'ap', 'm', 2.5, 'p', 2, 'b', ones(4, 1))), 'm whole');
check(throws(@() clsp('C', [1 1], 'b', 1, 'bounds', [2 1])), 'bounds lo > hi');
check(throws(@() clsp('C', [1 1], 'b', 1, 'alpha', 2)), 'alpha > 1');
check(throws(@() clsp('C', [1 1], 'b', 1, 'alpha', [0 1])), 'alpha vector');
check(throws(@() clsp('C', [1 1], 'b', 1, 'solver', 'osqp')), 'solver name');
check(throws(@() clsp('C', [1 1], 'b', 1, 'alpha', 0.5, 'solver', ...
                      'linprog')), 'linprog needs alpha = 0');
check(throws(@() clsp('C', [1 1], 'b', [1 2])), 'rows of A and b');
check(throws(@() clsp('C', [1 NaN], 'b', 1)), 'NaN in C');
check(throws(@() clsp('C', [1 1], 'b', 1, 'Z', [1 1; 0 1])), 'Z not idempotent');
check(throws(@() clsp('b', 1)), 'no C or M');
check(throws(@() clsp('C', [1 1], 'b', 1, 'colour', 1)), 'unknown option');

% corr (pyclsp 5.0.0 reference)
m = clsp('C', [1 2 0.5; 0 1 1; 1 -1 2], 'M', [1 1 1; 2 0 1], ...
         'b', [3 2 1 2.5 2], 'bounds', [0 Inf]);
[c, m] = clsp_corr(m);
check(abs(c.rmsa - 0.475594865605671) < 1e-12, 'corr rmsa');
check(rel(c.rmsa_i, [0.545544725589981, 0.5824823725107175, 0.2041241452319315]) < 1e-12, 'corr rmsa_i');
check(rel(c.rmsa_dkappaA, [-0.16848433385560124, 1.130080063420698, 1.210971167335059]) < 1e-9, 'corr dkappaA');
check(rel(c.rmsa_dnrmse, [-0.07858594703023095, -0.05248441336002954, -0.14283520365055127]) < 1e-9, 'corr dnrmse');
check(isequal(c.constraint(:).', [1 2 3]) && c.failures == 0, 'corr constraints');

% ttest
[t1, m] = clsp_ttest(m, 'sample_size', 30, 'seed', 1);
[t2, m] = clsp_ttest(m, 'sample_size', 30, 'seed', 1);
check(isequal(t1, t2), 'ttest reproducible');
check(t1.p_two_sided >= 0 && t1.p_two_sided <= 1 && ...
      abs(t1.p_one_left + t1.p_one_right - 1) < 1e-12, 'ttest p-values');
[s, m] = clsp_ttest(m, 'sample_size', 10, 'simulate', true, 'partial', true);
check(s.failures == 0 && isfinite(s.mean_null), 'ttest simulate');
check(throws(@() clsp_ttest(m, 'sample_size', 1)), 'ttest sample_size');
zz = clsp('C', [1 1], 'M', [1 0], 'b', [1 1]);
r = clsp_ttest(zz, 'sample_size', 5);
check(isnan(r.p_two_sided), 'ttest sd(b) = 0');

% cv_alpha: not informative without bounds; with bounds one fit per fold
u = clsp('C', [1 1 1 1], 'M', eye(4), 'b', [4 0.9 1.2 0.8 1.3]);
r = clsp_cv_alpha(u, 'folds', 2);
check(~r.informative && r.best == 1, 'cv_alpha not informative');
if toolbox
    cvm = clsp('C', [1 1 1 1], 'M', eye(4), 'b', [4 2.5 -0.5 1.2 0.8], ...
               'bounds', [0 Inf]);
    [r, cvm] = clsp_cv_alpha(cvm, 'folds', 2, 'seed', 1);
    check(numel(r.fits) == 10 && all(r.valid) && any(r.best == r.alpha) && ...
          isequal(cvm.cv_alpha_result, r), 'cv_alpha with bounds');
end
check(throws(@() clsp_cv_alpha(u, 'folds', 1)), 'cv_alpha folds');
check(throws(@() clsp_cv_alpha(u, 'alphas', [0.5 2])), 'cv_alpha alphas');

% regressions of the 1.0.0 release check
q = clsp('C', [1 2], 'b', -1, 'bounds', [-0.4 Inf; -Inf 2], 'Z', diag([1 0]));
check(max(abs(q.z - [-0.4; 0])) < 1e-10 && strcmp(q.status.final, ...
      'optimal'), 'M1 masked column, polish');
E = eye(9);                                            % equal bounds, rank 5
C9 = [kron(eye(3), ones(1, 3)); kron(ones(1, 3), eye(3)); E([2 4 9], :)];
B9 = [zeros(9, 1), Inf(9, 1)]; B9([2 4 9], :) = [2 2; 1 1; 3 3];
q = clsp('C', C9, 'b', [6 5 6 3 6 8 2 1 3], 'bounds', B9);
check(max(abs(q.z - [7/6; 2; 17/6; 1; 11/6; 13/6; 5/6; 13/6; 3])) < 1e-9 && ...
      strcmp(q.status.step1, 'converged'), 'O2 equal bounds');
q = clsp('C', 1, 'b', 1);
check(throws(@() clsp_solve(q, 'b', 'x')), 'M2 text b in a refit');
check(throws(@() clsp('C', 'ab', 'b', [1 2])), 'M2 text C');
check(throws(@() clsp('C', [1 2], 'b', 5, 'r', 1 + 1i)), 'M4 complex r');
check(throws(@() clsp('C', [1 2], 'b', 5, 'alpha', struct())), 'M3 alpha');
check(throws(@() clsp_corr(struct())) && ...
      throws(@() clsp_ttest(struct('A_base', []))) && ...
      throws(@() clsp_summary(struct())) && ...
      throws(@() clsp_cv_alpha(struct())), 'M3 not a fitted model');
check(throws(@() clsp_cv_alpha(u, 'folds', 2, 'seed', Inf)) && ...
      throws(@() clsp_ttest(u, 'distribution', struct())) && ...
      throws(@() clsp_cv_alpha(u, 'alphas', struct())), 'M3 options');
d7 = 2^-27; C7 = [1 1 0; d7 0 1];                      % genuine small sv
q = clsp('C', C7, 'b', [1 1], 'bounds', [-Inf Inf; -Inf Inf; 0 0]);
check(norm(C7 * q.z - [1; 1]) < 1e-6, 'M7 free-set direction kept');
q = clsp('C', [1; 2], 'b', [-1 -1], 'bounds', [0 Inf]);
check(abs(q.z) < 1e-12 && abs(q.residual - sqrt(2)) < 1e-12, ...
      'M8 single variable at its bound');
q = clsp('C', sparse(eye(2)), 'b', [1 1]);
check(max(abs(q.z - [1; 1])) < 1e-12, 'M10 sparse C');
H = 2^44; v = d7 * H / 2; C11 = [1 1 1 0; 0 d7 0 1];   % large fixed offsets
q = clsp('C', C11, 'b', [0 1], 'bounds', [-Inf Inf; -Inf Inf; -H -H; -v -v], ...
         'final', false);
check(norm(C11 * q.zhat - [0; 1]) < 1e-6, 'M11 direction under large offsets');
un = 1e-12; C13 = un * [1 1 0; 1e-9 0 1];             % tiny units
q = clsp('C', C13, 'b', un * [1 1], 'bounds', [-Inf Inf; -Inf Inf; 0 0], 'final', false);
check(norm(C13 * q.zhat - un * [1; 1]) / un < 1e-6, 'M13 Step 1 in tiny units');
q = clsp('C', [1 0], 'b', -1, 'bounds', [0 Inf], 'final', false);
check(isequal(q.zhat, [0; 0]) && abs(q.residual - 1) < 1e-12, ...
      'M12 zero free column');

% summary
s = clsp_summary(m);
check(strcmp(s.inverse, 'Moore-Penrose') && strcmp(s.x_bounds, '[0, Inf]'), 'summary');
q = clsp('C', eye(2), 'b', [1 2], 'Z', ones(2) / 2, 'tolerance', 0.3, 'final', false);
s = clsp_summary(q);                                   % Z = I within tolerance?
check(strcmp(s.inverse, 'Bott-Duffin'), 'M17 summary inverse (np.allclose)');

% diagnostic counts above 2^31 - 1 (as pyclsp), the RNG state kept
q = clsp('C', eye(2), 'b', [1 2]);
st = rng;
check(throws(@() clsp_ttest(q, 'sample_size', 2^100)) && isequal(st, rng), ...
      'M16 ttest sample_size bound');
check(throws(@() clsp_cv_alpha(q, 'folds', 2^31)), 'M16 cv_alpha folds bound');

% 1.0.1: corr refits with the fitted cond_tolerance, a surplus RHS entry,
% the Z message, a bounded fit in other units
C = diag([1 1e-8 1e-10]);
q = clsp('C', C, 'b', ones(3, 1), 'cond_tolerance', 1e-6);
ref = zeros(3, 1);
for k = 1:3
    t = clsp('C', C(setdiff(1:3, k), :), 'b', ones(2, 1), 'cond_tolerance', 1e-6);
    ref(k) = t.kappaA - q.kappaA;
end
[~, q2] = clsp_corr(q);
check(isequal(q.cond_tolerance, 1e-6) && ...
      max(abs(q2.rmsa_dkappaA(:) - ref)) < 1e-8, '1.0.1 corr cond_tolerance');
check(throws(@() clsp('problem', 'ap', 'm', 2, 'p', 2, 'b', [1 1 1 1 999], ...
                     'zero_diagonal', true)), '1.0.1 zero_diagonal surplus b');
q = clsp('problem', 'ap', 'm', 2, 'p', 2, 'b', [1 1 1 1], 'zero_diagonal', true);
check(numel(q.b) == 6 && all(q.b(5:6) == 0), '1.0.1 zero_diagonal b');
msg = '';
try, clsp('C', 1, 'b', 1, 'Z', 2); catch err, msg = err.message; end
check(~isempty(strfind(msg, 'not symmetric and idempotent')), '1.0.1 Z message');
C = [1 2 0 1 3 1; 0 1 1 2 1 0; 2 0 1 1 0 1; 1 1 2 0 1 2];
b = C * [1; -1; 2; -0.5; 1; 0.3];
q = clsp('C', C, 'b', b, 'bounds', [0 Inf]);
for s = [1e-9 1e9]
    t = clsp('C', C, 'b', b * s, 'bounds', [0 Inf]);
    check(max(abs(t.x(:) / s - q.x(:))) < 1e-8, sprintf('1.0.1 units %g', s));
end
% the projector check is absolute (a relative 1e-5 accepted Z = 0.999995)
check(throws(@() clsp('C', 1, 'b', 1, 'Z', 0.999995, 'tolerance', 1e-12)), ...
      '1.0.1 Z absolute');
P = [1 1; 1 -1; 0 2];
Z = P * ((P.' * P) \ P.');
q = clsp('C', eye(3), 'b', [1; 2; 3], 'Z', Z);
check(max(abs(q.z(:) - Z * [1; 2; 3])) < 1e-8, '1.0.1 Z computed projector');

if isempty(fails)
    fprintf('mclsp: all %d tests passed\n', n);
else
    fprintf('mclsp: %d of %d tests failed:\n', numel(fails), n);
    fprintf('  %s\n', fails{:});
    error('mclsp:test', 'tests failed');
end
end
