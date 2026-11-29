function [res, model] = clsp_corr(model, varargin)
%CLSP_CORR Structural correlogram of the CLSP constraint part.
%     [res, model] = clsp_corr(model, 'reset', false, 'threshold', 0)
%
%   Computes the structural correlogram of the CLSP constraint part: a
%   row-deletion sensitivity analysis on the canonical constraint matrix [C
%   | S], denoted as C_canon, which evaluates the marginal effect of each
%   constraint row on numerical stability, angular alignment, and estimator
%   sensitivity. For each row i of C_canon, it computes the Root Mean Square
%   Alignment RMSA_i with all other rows, the changes in the condition
%   numbers kappa(C), kappa(B) and kappa(A) when row i is deleted, and the
%   changes in nrmse and in the norms of zhat, z and x. Each deletion is
%   followed by a refit with the fitted settings (final, alpha, r, rcond, Z,
%   tolerance, iteration_limit, bounds, slack_sign, scale), i.e. k refits
%   for k constraint rows. Warnings of the individual refits are silenced;
%   the refits whose first step did not converge or whose second step fell
%   back to zhat are counted and reported by one summary warning with their
%   count and reasons.
%
%   The values are stored in the returned model and reused unless 'reset' is
%   true or the model was refitted; 'threshold', if positive, limits the
%   output to constraints with RMSA_i >= threshold; it must be a finite
%   number.
%
%   Returns:
%
%   a struct res: constraint (1-based indices), rmsa_i, rmsa_dkappaC,
%   rmsa_dkappaB, rmsa_dkappaA, rmsa_dnrmse, rmsa_dzhat, rmsa_dz, rmsa_dx
%   (per-row values), rmsa (total RMSA) and failures (number of failed
%   refits), and the model with these values stored (MATLAB structs are
%   values: keep the second output to keep them).
%
%   Example:
%     % AP (TM) 3 x 3 with known totals and five noisy known cells, x >= 0
%     X = [2 1 1; 0 3 2; 1 2 3]; Xt = X'; cells = [1 3 5 7 9]; I = eye(9);
%     b = [sum(X, 2); sum(X, 1)'; Xt(cells)' + [0.2; -0.1; 0.1; 0; -0.2]];
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, 'M', I(cells, :), ...
%                  'b', b, 'bounds', [0 Inf]);
%     [res, model] = clsp_corr(model);    % one refit per constraint row
%     disp(round(res.rmsa_i', 4)); disp(round(res.rmsa, 4))
%
%   See also CLSP, CLSP_TTEST.
o = opts_(struct('reset', false, 'threshold', 0), varargin, 'clsp_corr');
helpers_('fitted', model, 'corr');
helpers_('flag', o.reset, 'reset');
if ~(isnumeric(o.threshold) && isscalar(o.threshold) && ...
        isreal(o.threshold) && isfinite(o.threshold))
    error('mclsp:input', 'threshold must be a finite number.');
end
k = model.C_idx(1); p = model.C_idx(2);
C = model.A(1:k, :);
nrm = sqrt(sum(C.^2, 2));
G = (C ./ nrm) * (C ./ nrm).';                         % cosines of the rows
% (RMSA) Total RMSA (no pair of rows: NaN)
if isempty(model.rmsa) || o.reset
    if k < 2
        model.rmsa = NaN;
    else
        model.rmsa = sqrt(sum(G(triu(true(k), 1)).^2) * 2 / k / (k - 1));
    end
end
% (RMSA) Constraint-wise RMSA, changes in condition numbers, and GoF
if numel(model.rmsa_i) ~= k || o.reset
    f = {'rmsa_i', 'rmsa_dkappaC', 'rmsa_dkappaB', 'rmsa_dkappaA', ...
         'rmsa_dnrmse', 'rmsa_dzhat', 'rmsa_dz', 'rmsa_dx'};
    for q = 1:numel(f), model.(f{q}) = NaN(k, 1); end
    fails = {};
    tmp = model;
    for i = 1:k
        keep = setdiff(1:size(model.A_base, 1), i);
        tmp.A_base = model.A_base(keep, :);
        tmp.b = model.b(keep);
        tmp.C_idx = [k - 1, p];
        [tmp, fail] = refit_(tmp, model);
        if ~isempty(fail), fails{end + 1} = fail; end  %#ok<AGROW>
        if k >= 2
            g = G(i, :); g(i) = [];
            model.rmsa_i(i) = sqrt(sum(g.^2) / (k - 1));
        end
        model.rmsa_dkappaC(i) = tmp.kappaC - model.kappaC;
        model.rmsa_dkappaB(i) = tmp.kappaB - model.kappaB;
        model.rmsa_dkappaA(i) = tmp.kappaA - model.kappaA;
        model.rmsa_dnrmse(i)  = tmp.nrmse  - model.nrmse;
        model.rmsa_dzhat(i)   = norm(tmp.zhat)      - norm(model.zhat);
        model.rmsa_dz(i)      = norm(tmp.z)         - norm(model.z);
        model.rmsa_dx(i)      = norm(tmp.x, 'fro')  - norm(model.x, 'fro');
    end
    model.rmsa_failures = numel(fails);
    if ~isempty(fails)
        warning('mclsp:warn', 'corr(): %d of %d refits failed (%s)', ...
                numel(fails), k, strjoin(unique(fails), '; '));
    end
end
% Return the correlogram
idx = find(model.rmsa_i >= o.threshold);
res = struct('constraint', idx, 'rmsa_i', model.rmsa_i(idx), ...
             'rmsa_dkappaC', model.rmsa_dkappaC(idx), ...
             'rmsa_dkappaB', model.rmsa_dkappaB(idx), ...
             'rmsa_dkappaA', model.rmsa_dkappaA(idx), ...
             'rmsa_dnrmse', model.rmsa_dnrmse(idx), ...
             'rmsa_dzhat', model.rmsa_dzhat(idx), ...
             'rmsa_dz', model.rmsa_dz(idx), 'rmsa_dx', model.rmsa_dx(idx), ...
             'rmsa', model.rmsa, 'failures', model.rmsa_failures);
end
