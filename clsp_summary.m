function out = clsp_summary(model)
%CLSP_SUMMARY Summary of a fitted CLSP model.
%     clsp_summary(model)
%     s = clsp_summary(model)
%
%   Without an output, clsp_summary prints the tables of Examples 1 and 5
%   (Estimator Configuration, Numerical Stability, Goodness of Fit),
%   including Bounds (x), Slack sign (S >= 0), Column scaling, Fixed
%   variables and rank, and the RMSA block after clsp_corr. With an output,
%   it returns these values as a struct instead (inverse ('Bott-Duffin' or
%   'Moore-Penrose'), rcond, tolerance, iteration_limit, slack_sign, scale,
%   r, r_max, rank, final, alpha, rho, residual, status, kappaC, kappaB,
%   kappaA, r2_partial, nrmse, nrmse_partial, the bands reduced to min, max,
%   mean and sd, seed, x_bounds ('none', '[lo, hi]' or the ranges of the
%   lower and upper bounds) and n_fixed (number of components of z fixed at
%   a bound in the first step)).
%
%   Example:
%     % AP (TM) 3 x 3 with known totals and five noisy known cells, x >= 0
%     X = [2 1 1; 0 3 2; 1 2 3]; Xt = X'; cells = [1 3 5 7 9]; I = eye(9);
%     b = [sum(X, 2); sum(X, 1)'; Xt(cells)' + [0.2; -0.1; 0.1; 0; -0.2]];
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, 'M', I(cells, :), ...
%                  'b', b, 'bounds', [0 Inf]);
%     clsp_summary(model)                % prints the tables
%     s = clsp_summary(model); disp(s.n_fixed)
%
%   See also CLSP, CLSP_CORR.
helpers_('fitted', model, 'summary');
Z = model.Z;
s = struct();
I = eye(size(Z, 1));                     % np.allclose(Z, I, rtol, atol)
if isequal(size(Z), size(I)) && ...
        all(abs(Z(:) - I(:)) <= model.tolerance * (1 + abs(I(:))))
    s.inverse = 'Moore-Penrose';
else
    s.inverse = 'Bott-Duffin';
end
s.r = model.r; s.r_max = model.r_max; s.tolerance = model.tolerance;
s.final = model.final; s.alpha = model.alpha;
if isempty(model.bounds)
    s.x_bounds = 'none';
elseif all(model.x_lb == model.x_lb(1)) && all(model.x_ub == model.x_ub(1))
    s.x_bounds = sprintf('[%g, %g]', model.x_lb(1), model.x_ub(1));
else
    s.x_bounds = sprintf('lb in [%g, %g], ub in [%g, %g]', min(model.x_lb), ...
                         max(model.x_lb), min(model.x_ub), max(model.x_ub));
end
s.slack_sign = model.slack_sign; s.scale = model.scale;
s.n_fixed = sum(model.fixed);
s.kappaC = model.kappaC; s.kappaB = model.kappaB; s.kappaA = model.kappaA;
s.rank = model.rank; s.rho = model.rho; s.residual = model.residual;
s.status = model.status; s.rmsa = model.rmsa;
for f = {'rmsa_i', 'rmsa_dkappaC', 'rmsa_dkappaB', 'rmsa_dkappaA', ...
         'rmsa_dnrmse', 'rmsa_dzhat', 'rmsa_dz', 'rmsa_dx', 'z_lower', ...
         'z_upper', 'x_lower', 'x_upper', 'y_lower', 'y_upper'}
    s.(f{1}) = stats_(model.(f{1}));
end
s.r2_partial = model.r2_partial; s.nrmse = model.nrmse;
s.nrmse_partial = model.nrmse_partial; s.seed = model.seed;
if nargout > 0
    out = s;
    return;
end
fprintf('Estimator Configuration:\n');
line_('Generalized inverse', s.inverse);
line_('Iterations (r)', s.r);
line_('Tolerance', s.tolerance);
line_('Final correction', s.final);
line_('Regularization (alpha)', s.alpha);
line_('Bounds (x)', s.x_bounds);
line_('Slack sign (S >= 0)', s.slack_sign);
line_('Column scaling', s.scale);
line_('Fixed variables', s.n_fixed);
fprintf('\nNumerical Stability:\n');
for f = {'kappaC', 'kappaB', 'kappaA', 'rank'}, line_(f{1}, s.(f{1})); end
if ~isempty(s.rmsa)
    line_('rmsa', s.rmsa);
    for f = {'i', 'dkappaC', 'dkappaB', 'dkappaA', 'dnrmse', 'dzhat', ...
             'dz', 'dx'}
        stats_line_(f{1}, s.(['rmsa_' f{1}]));
    end
end
fprintf('\nGoodness of Fit:\n');
for f = {'r2_partial', 'nrmse', 'nrmse_partial'}, line_(f{1}, s.(f{1})); end
for f = {'z_lower', 'z_upper', 'x_lower', 'x_upper', 'y_lower', 'y_upper'}
    stats_line_(f{1}, s.(f{1}));
end
end

function v = stats_(x)
x = x(:); x = x(~isnan(x));
if isempty(x)
    v = struct('min', NaN, 'max', NaN, 'mean', NaN, 'sd', NaN);
else
    if numel(x) > 1, sd = std(x); else, sd = NaN; end
    v = struct('min', min(x), 'max', max(x), 'mean', mean(x), 'sd', sd);
end
end

function s = fmt_(x)
% the number format of pyclsp's summary (width 10)
if ischar(x), s = x; return; end
if islogical(x), if x, s = 'true'; else, s = 'false'; end, return; end
if isempty(x), s = '[]'; return; end
if isnan(x), s = 'NaN'; return; end
if x == round(x) && abs(x) < 1e6 && ~isinf(x), s = sprintf('%d', x); return; end
s = sprintf('%.4f', x);
if ~(abs(x) >= 1e-5 && abs(x) < 1e6 && numel(s) <= 10)
    s = sprintf('%.3e', x);
end
end

function line_(label, v)
fprintf('  %-24s%12s\n', [label ':'], fmt_(v));
end

function stats_line_(label, v)
fprintf('  %-14s  min=%10s  max=%10s  mean=%10s  sd=%10s\n', [label ':'], ...
        fmt_(v.min), fmt_(v.max), fmt_(v.mean), fmt_(v.sd));
end
