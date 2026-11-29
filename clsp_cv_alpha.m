function [res, model] = clsp_cv_alpha(model, varargin)
%CLSP_CV_ALPHA Select alpha of Step 2 by K-fold cross-validation.
%     [res, model] = clsp_cv_alpha(model, 'alphas', [0 0.25 0.5 0.75 1], 'folds', 5, 'seed', [], ...
%                                  'refit', false)
%
%   Selects alpha for the second step by K-fold cross-validation over the M
%   rows (see Choosing alpha by Cross-Validation). For each fold and each
%   candidate alpha, the model is refitted without the held-out rows with
%   the fitted settings (final, r, rcond, Z, tolerance, iteration_limit,
%   bounds, slack_sign, scale), b_M of the held-out rows is predicted by
%   M*x, and the root mean squared prediction error (RMSE) is recorded
%   (numel(alphas)*folds refits). 'alphas' is a vector of values in [0, 1].
%   The candidates between 0 and 1 are comparable only for the units of the
%   fitted data (see Limitations). Every fold fit is checked, a failed one
%   is retried once with the other solver (the dual Newton method for alpha
%   = 1, quadprog for alpha = 0), and an alpha with a failed fold is
%   invalid. 'seed' is handled as in clsp_ttest. If 'refit' is true and the
%   result is informative, the returned model is refitted with the best
%   alpha.
%
%   Returns:
%
%   a struct res (also stored in model.cv_alpha_result): alpha (candidates),
%   cv_rmse_mean and cv_rmse_sd (mean and standard deviation of the RMSE
%   over the folds for each alpha, NaN if no refit was made or alpha is
%   invalid), best (alpha with the smallest mean RMSE among the valid alpha;
%   1 if the result is not informative; NaN if no alpha or alpha = 1 is
%   invalid), informative, reason, valid (whether all folds of each alpha
%   are valid), failures (struct array of the failed fold fits, alpha, fold,
%   reason, folds 1-based) and fits (struct array of all fold fits, alpha,
%   fold, solver, retry, valid), and the (refitted) model. An mclsp:input
%   error is raised for a model that is not fitted, invalid 'alphas' or
%   invalid 'folds'.
%
%   Example:
%     % AP (TM) 3 x 3 with known totals and five noisy known cells, x >= 0
%     X = [2 1 1; 0 3 2; 1 2 3]; Xt = X'; cells = [1 3 5 7 9]; I = eye(9);
%     b = [sum(X, 2); sum(X, 1)'; Xt(cells)' + [0.2; -0.1; 0.1; 0; -0.2]];
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, 'M', I(cells, :), ...
%                  'b', b, 'bounds', [0 Inf]);
%     w = warning('off', 'mclsp:warn');  % "not informative"
%     res = clsp_cv_alpha(model, 'folds', 2, 'seed', 1);
%     warning(w); disp(res.reason)
%
%   See also CLSP, CLSP_TTEST.
o = opts_(struct('alphas', [0 0.25 0.5 0.75 1], 'folds', 5, 'seed', [], ...
                 'refit', false), varargin, 'clsp_cv_alpha');
helpers_('fitted', model, 'cv_alpha');
al = o.alphas;
if ~(isnumeric(al) && isvector(al) && ~isempty(al) && isreal(al) && ...
        all(isfinite(al)) && all(al >= 0 & al <= 1))
    error('mclsp:input', 'alphas must be a sequence of values in [0, 1], got %s.', ...
          helpers_('show', al));
end
f = o.folds;
if ~(isnumeric(f) && isscalar(f) && isreal(f) && isfinite(f) && f >= 2 && ...
        f <= 2^31 - 1 && f == round(f))                % as pyclsp
    error('mclsp:input', 'folds must be an integer >= 2, got %s.', ...
          helpers_('show', f));
end
helpers_('flag', o.refit, 'refit');
if ~isempty(o.seed)
    helpers_('seed', o.seed);
    model.seed = o.seed;
end
al = double(al(:)).';
k = model.C_idx(1); n = model.C_idx(2);
l = size(model.A_base, 1) - k;                         % number of M rows
bounded = any(isfinite(model.x_lb)) || any(isfinite(model.x_ub)) || ...
          (model.slack_sign && model.S_idx(2) >= model.S_idx(1));
Z_diag = helpers_('isdiag', model.Z, model.tolerance);
if l == 0
    reason = 'no M rows';
elseif l < f
    reason = sprintf('fewer M rows (%d) than folds (%d)', l, f);
elseif ~model.final
    reason = 'final is False, alpha is not used';
elseif ~bounded && Z_diag
    reason = ['no bounds or slack signs and a diagonal Z, Step 2 returns ' ...
              'zhat for every alpha'];
else
    reason = '';
end
% RMSE of the held-out M rows for each fold and alpha
rmse = NaN(numel(al), min(f, max(l, 1)));
valid = true(1, numel(al));
fails = struct('alpha', {}, 'fold', {}, 'reason', {});
fits = struct('alpha', {}, 'fold', {}, 'solver', {}, 'retry', {}, 'valid', {});
if isempty(reason)
    state = rng;
    rng(model.seed);
    perm = randperm(l);                                % random folds
    rng(state);
    sizes = floor(l / f) + ((1:f) <= mod(l, f));
    ends = cumsum(sizes);
    tmp = model;
    for q = 1:f
        h = k + perm(ends(q) - sizes(q) + 1:ends(q));
        keep = setdiff(1:size(model.A_base, 1), h);
        tmp.A_base = model.A_base(keep, :);
        tmp.b = model.b(keep);
        for ia = 1:numel(al)
            retry = '';
            alt = {[]};
            if al(ia) == 1, alt{2} = 'dual newton';
            elseif al(ia) == 0, alt{2} = 'quadprog'; end
            for ks = 1:numel(alt)
                [tmp, err] = refit_(tmp, model, al(ia), alt{ks});
                if isempty(err), break; end
                if isempty(retry), retry = [tmp.status.solver ': ' err]; end
            end
            if isempty(retry), retry = tmp.status.retry; end
            fits(end + 1) = struct('alpha', al(ia), 'fold', q, ...
                'solver', tmp.status.solver, 'retry', retry, ...
                'valid', isempty(err));                %#ok<AGROW>
            if ~isempty(err)                           % invalid alpha
                valid(ia) = false;
                fails(end + 1) = struct('alpha', al(ia), 'fold', q, ...
                                        'reason', err); %#ok<AGROW>
                continue;
            end
            e = model.b(h) - model.A_base(h, 1:n) * tmp.z(1:n);
            rmse(ia, q) = sqrt(mean(e.^2));
        end
    end
end
rmse(~valid, :) = NaN;                                 % no partial scores
mean_r = mean(rmse, 2).';
vv = al; vv(~valid) = -Inf;
[~, i_one] = max(vv);
if ~isempty(fails)
    warning('mclsp:warn', 'cv_alpha(): alpha = [%s] invalid, %d failed fold fits (%s)', ...
            strjoin(arrayfun(@(v) sprintf('%g', v), al(~valid), ...
            'UniformOutput', false), ', '), numel(fails), ...
            strjoin(unique({fails.reason}), '; '));
end
if isempty(reason) && sum(valid) < 2
    if ~any(valid), reason = 'no valid alpha'; else, reason = 'one valid alpha'; end
end
if l > 0, s_b = sqrt(mean(model.b(k + (1:l)).^2)); else, s_b = 0; end
tie = @(v) model.tolerance * max(abs(v), s_b);
fin = mean_r(~isnan(mean_r));
if isempty(reason) && max(abs(fin - mean_r(i_one))) <= tie(mean_r(i_one))
    reason = 'all alpha give the same predictions';
end
if ~isempty(reason) && (~any(valid) || any([fails.alpha] == 1))
    best = NaN;
elseif ~isempty(reason)
    best = 1;
elseif mean_r(i_one) <= min(fin) + tie(min(fin))
    best = al(i_one);
else
    mr = mean_r; mr(isnan(mr)) = Inf;
    [~, ib] = min(mr);
    best = al(ib);
end
if ~isempty(reason)
    warning('mclsp:warn', 'cv_alpha() is not informative (%s); best = %g', ...
            reason, best);
end
% Refit with the best alpha and return the result
if o.refit && isempty(reason)
    model = clsp_solve(model, 'final', model.final, 'alpha', best, ...
                       'r', model.r_max);
end
sd = NaN(1, numel(al));
for ia = 1:numel(al)
    v = rmse(ia, :);
    if numel(v) > 1, sd(ia) = std(v); end
end
if isempty(reason), r_out = 'smallest mean RMSE'; else, r_out = reason; end
res = struct('alpha', al, 'cv_rmse_mean', mean_r, 'cv_rmse_sd', sd, ...
             'best', best, 'informative', isempty(reason), ...
             'reason', r_out, 'valid', valid, 'failures', fails, ...
             'fits', fits);
model.cv_alpha_result = res;
end
