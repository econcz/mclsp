function [res, model] = clsp_cv_alpha(model, varargin)
%CLSP_CV_ALPHA Select alpha of Step 2 by K-fold cross-validation.
%   [RES, MODEL] = CLSP_CV_ALPHA(MODEL, 'Name', Value, ...) compares the
%   candidate values of alpha by K-fold cross-validation over the M rows
%   and returns the result (and the model, refitted with the best alpha if
%   'refit' is true).
%
%   Syntax
%
%     [res, model] = clsp_cv_alpha(model)
%     [res, model] = clsp_cv_alpha(model, ...
%                                  'alphas', [0 0.25 0.5 0.75 1], ...
%                                  'folds', 5, 'seed', [], 'refit', false)
%
%   Arguments
%
%     model : struct
%       A fitted model (else an mclsp:input error, "cv_alpha() requires a
%       fitted model.").
%
%     'alphas' : numeric vector, default = [0 0.25 0.5 0.75 1]
%       The candidates, a non-empty real vector of values in [0, 1] (else
%       an mclsp:input error, "alphas must be a sequence of values in
%       [0, 1], got ...."). The candidates between 0 and 1 are comparable
%       only for the units of the fitted data (their effect depends on the
%       units of x, see Limitations in CLSP).
%
%     'folds' : integer, default = 5
%       The number of folds K, a whole number >= 2 (at most 2^31 - 1; else
%       an mclsp:input error, "folds must be an integer >= 2, got ....").
%
%     'seed' : integer or [], default = []
%       Overrides the stored seed (123456789); handled as in CLSP_TTEST.
%
%     'refit' : logical, default = false
%       If true and the result is informative, the returned model is
%       refitted with the best alpha and the fitted settings (final, r,
%       cond_tolerance and the solver of the fit, if it applies at that
%       alpha, included).
%
%   Details
%
%   The M rows are split at random into K folds of sizes floor(l/K) or
%   floor(l/K) + 1; the constraint rows C are never held out. For each
%   fold and each candidate alpha, the model is refitted without the
%   held-out rows with the fitted settings (final, r, rcond, Z, tolerance,
%   iteration_limit, cond_tolerance, bounds, slack_sign, scale) and the
%   solver of the fit (solver_args; 'linprog' only at alpha = 0 and
%   'dual newton' only at alpha = 1, else the default solvers), b_M of the
%   held-out rows is predicted by M*x, and the root mean squared
%   prediction error (RMSE, range-safe) is recorded (numel(alphas)*K
%   refits). Every fold fit is checked: it is valid only if its Step 1 is
%   'converged' or 'bvls fallback' and its Step 2 is not a fallback to
%   zhat. A failed fold fit is retried once with the other solver (the
%   dual Newton method at alpha = 1, quadprog at alpha = 0, unless the
%   failed fit already used it; the reason of the failure is recorded in
%   fits); an alpha with a failed fold is invalid (NaN scores, excluded
%   from the selection, never averaged over fewer folds, a warning).
%
%   The result is not informative (best = 1, a warning, no refit) if there
%   are no M rows, fewer M rows than folds, final is false, no bounds or
%   slack signs are active and Z is diagonal (Step 2 then returns zhat for
%   every alpha; no refits are made in these four cases), all alpha give
%   the same mean RMSE (within tolerance*max(mean RMSE, RMS of b_M)) or
%   fewer than two alpha are valid (best = NaN if no alpha or alpha = 1 is
%   invalid). The largest valid candidate (alpha = 1 if it is valid) is
%   selected if its mean RMSE lies within that tolerance of the smallest
%   one; otherwise the alpha with the smallest mean RMSE is, so that
%   between other candidates equal up to rounding the choice can depend on
%   rounding.
%
%   Returns
%
%   RES, a struct (also stored in model.cv_alpha_result):
%     alpha - the candidates
%     cv_rmse_mean, cv_rmse_sd - the mean and the standard deviation of
%       the RMSE over the folds for each alpha (NaN if no refit was made
%       or alpha is invalid)
%     best - the alpha with the smallest mean RMSE (see the tie rule
%       above; 1 if the result is not informative; NaN if no alpha or
%       alpha = 1 is invalid)
%     informative - whether alpha changes the predictions
%     reason - the reason of the result ('smallest mean RMSE' if
%       informative)
%     valid - whether all folds of each alpha are valid
%     failures - a struct array of the failed fold fits (alpha, fold,
%       reason; folds 1-based)
%     fits - a struct array of all fold fits (alpha, fold, solver, retry,
%       valid); retry: the reasons of the Step 2 retries, or the reason of
%       the fold fit's retry with the other solver, or ''
%   MODEL, the refitted model if 'refit' is true and the result is
%   informative, else the model passed in; in both, cv_alpha_result holds
%   RES.
%
%   Warnings and troubleshooting
%
%   - "cv_alpha(): alpha = [<alphas>] invalid, <N> failed fold fits
%     (<reasons>)". Fold fits that failed also after the retry; these
%     alpha are excluded from the selection (valid, failures). Inspect
%     failures; the causes are those of the warnings of CLSP. Without the
%     Optimization Toolbox, every alpha < 1 is invalid.
%   - "cv_alpha() is not informative (<reason>); best = <best>". The
%     reason is one of: no M rows; fewer M rows (l) than folds (K); final
%     is False, alpha is not used; no bounds or slack signs and a
%     diagonal Z, Step 2 returns zhat for every alpha; no valid alpha;
%     one valid alpha; all alpha give the same predictions. This is
%     expected when alpha cannot change the estimate: keep alpha = 1.
%     Otherwise, reduce 'folds' or inspect failures.
%
%   Limitations
%
%   The scores assume that holding out random M rows is appropriate:
%   time-dependent data need a suitable split design (not provided), and
%   constraint rows derived from the observed b_M leak the held-out
%   outcomes into the fit. Small differences between the candidates need
%   not translate into a better estimate. The folds differ from those of
%   pyclsp and rclsp (MATLAB's rng).
%
%   References
%
%   Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular
%   Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems.
%   Mathematics, 13(21), 3476. https://doi.org/10.3390/math13213476
%
%   Examples
%
%     % AP (TM) 3 x 3 with known totals and five noisy known cells, x >= 0
%     X = [2 1 1; 0 3 2; 1 2 3]; Xt = X'; cells = [1 3 5 7 9]; I = eye(9);
%     b = [sum(X, 2); sum(X, 1)'; Xt(cells)' + [0.2; -0.1; 0.1; 0; -0.2]];
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, 'M', I(cells, :), ...
%                  'b', b, 'bounds', [0 Inf]);
%     w = warning('off', 'mclsp:warn');  % e.g. "not informative"
%     [res, model] = clsp_cv_alpha(model, 'folds', 5, 'seed', 1, ...
%                                  'refit', true);
%     warning(w); disp(round(res.cv_rmse_mean, 4)); disp(res.reason)
%     disp(model.alpha)
%
%   See also CLSP, CLSP_SOLVE, CLSP_TTEST, CLSP_CORR.
o = opts_(struct('alphas', [0 0.25 0.5 0.75 1], 'folds', 5, 'seed', [], ...
                 'refit', false), varargin, 'clsp_cv_alpha');
helpers_('fitted', model, 'cv_alpha');
al = o.alphas;
if ~(isnumeric(al) && isvector(al) && ~isempty(al) && isreal(al) && ...
        all(isfinite(al)) && all(al >= 0 & al <= 1))
    error('mclsp:input', ...
          'alphas must be a sequence of values in [0, 1], got %s.', ...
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
% the RMSE of the held-out M rows for each fold and alpha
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
            % the solver of the fit (if it applies at this alpha), then
            % once the other solver: the dual Newton method at alpha = 1,
            % quadprog at alpha = 0 (unless the first fit used it)
            retry = '';
            alt = {[]};
            if al(ia) == 1, alt{2} = 'dual newton';
            elseif al(ia) == 0, alt{2} = 'quadprog'; end
            for ks = 1:numel(alt)
                if ks > 1 && strcmpi(tmp.status.solver, alt{ks}), break; end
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
            rmse(ia, q) = helpers_('rms', e);                % range-safe
        end
    end
end
rmse(~valid, :) = NaN;                                 % no partial scores
mean_r = mean(rmse, 2).';
vv = al; vv(~valid) = -Inf;
[~, i_one] = max(vv);
if ~isempty(fails)
    warning('mclsp:warn', ...
            'cv_alpha(): alpha = [%s] invalid, %d failed fold fits (%s)', ...
            strjoin(arrayfun(@(v) sprintf('%g', v), al(~valid), ...
                             'UniformOutput', false), ', '), ...
            numel(fails), strjoin(unique({fails.reason}), '; '));
end
if isempty(reason) && sum(valid) < 2
    if ~any(valid)
        reason = 'no valid alpha';
    else
        reason = 'one valid alpha';
    end
end
if l > 0, s_b = helpers_('rms', model.b(k + (1:l))); else, s_b = 0; end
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
% refit with the best alpha and return the result
if o.refit && isempty(reason)
    % the fitted settings, cond_tolerance and the solver of the fit
    s_fit = helpers_('fit_solver', model, best);
    model = clsp_solve(model, 'final', model.final, 'alpha', best, ...
                       'r', model.r_max, ...
                       'cond_tolerance', model.cond_tolerance, ...
                       'solver', s_fit);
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
