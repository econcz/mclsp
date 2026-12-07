function [res, model] = clsp_corr(model, varargin)
%CLSP_CORR Structural correlogram of the CLSP constraint rows.
%   [RES, MODEL] = CLSP_CORR(MODEL, 'Name', Value, ...) computes the
%   structural correlogram of the constraint system of a fitted model: a
%   row-deletion sensitivity analysis of the canonical constraint matrix
%   C_canon = [C S 0], the first k rows of A, which evaluates the marginal
%   effect of each constraint row on numerical stability, angular
%   alignment and estimator sensitivity.
%
%   Syntax
%
%     [res, model] = clsp_corr(model)
%     [res, model] = clsp_corr(model, 'reset', false, 'threshold', 0)
%
%   Arguments
%
%     model : struct
%       A fitted model (else an mclsp:input error, "corr() requires a
%       fitted model.").
%
%     'reset' : logical, default = false
%       If true, forces the recomputation of all diagnostic values;
%       otherwise, the values stored in the model by an earlier call are
%       reused (they are cleared by a new fit). True or false (also 0 or
%       1), else an mclsp:input error.
%
%     'threshold' : numeric, default = 0
%       If positive, limits the output to the constraints with
%       RMSA_i >= threshold. A finite number (else an mclsp:input error,
%       "threshold must be a finite number."); it does not change the
%       stored values or rmsa.
%
%   Details
%
%   For each row i of C_canon, clsp_corr computes:
%   - the root mean square alignment RMSA_i of row i with all other rows
%     j ~= i, sqrt(sum_{j ~= i} cos^2(c_i, c_j) / (k - 1)), where
%     cos(c_i, c_j) is the cosine of the angle between the two rows;
%   - the changes of the condition numbers kappa(C), kappa(B) and kappa(A)
%     (the fields kappaC, kappaB and kappaA) when row i is deleted;
%   - the effect on the estimate: the changes of nrmse and of the norms of
%     zhat, z and x (||x||_2, the Frobenius norm of the matrix x for AP).
%   Additionally, it computes the total RMSA across all rows,
%   sqrt(2*sum_{i<j} cos^2(c_i, c_j) / (k*(k - 1))), which summarizes the
%   overall angular alignment of the constraint block (NaN for fewer than
%   2 rows).
%
%   Each deletion is followed by a refit with the fitted settings (final,
%   alpha, r, rcond, Z, tolerance, iteration_limit, cond_tolerance,
%   bounds, slack_sign, scale) and the solver of the fit (solver_args, see
%   CLSP), i.e. k refits for k constraint rows. The warnings of the
%   individual refits are silenced; instead, the refits whose Step 1 did
%   not converge (neither 'converged' nor 'bvls fallback') or whose Step 2
%   fell back to zhat are counted and reported by one summary warning with
%   their count and reasons. The row norms and the norms of zhat, z and x
%   are computed without overflow or underflow (each vector scaled by the
%   power of 2 of its largest entry, exactly).
%
%   Returns
%
%   RES, a struct of per-row values:
%     constraint - the indices of the constraint rows (1-based)
%     rmsa_i - RMSA_i
%     rmsa_dkappaC, rmsa_dkappaB, rmsa_dkappaA - the changes of kappa(C),
%       kappa(B) and kappa(A) after deleting row i
%     rmsa_dnrmse - the change of the NRMSE after deleting row i
%     rmsa_dzhat, rmsa_dz, rmsa_dx - the changes of ||zhat||_2, ||z||_2
%       and ||x||_2 (or ||x||_F) after deleting row i
%     rmsa - the total RMSA
%     failures - the number of failed refits (rmsa_failures in the model)
%   MODEL, the model with these values stored (MATLAB structs are values:
%   keep the second output to keep them).
%
%   Warnings and troubleshooting
%
%   - "corr(): <N> of <k> refits failed (<reasons>)". N of the k
%     row-deletion refits had a Step 1 that did not converge (step1: ...)
%     or a Step 2 fallback (final: ...); they are counted in failures, and
%     their values are still included in the correlogram. Interpret the
%     affected rows with care; the causes are those of the warnings of
%     CLSP.
%
%   Limitations
%
%   The RMSA and the correlogram describe the geometry of the constraint
%   rows and the effect of deleting them, not statistical significance.
%   Each call makes k refits, which can be slow for large models.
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
%     [res, model] = clsp_corr(model);    % one refit per constraint row
%     disp(round(res.rmsa_i', 4)); disp(round(res.rmsa, 4))
%     res = clsp_corr(model, 'threshold', 0.5);   % rows with RMSA_i >= 0.5
%     disp(res.constraint')
%
%   See also CLSP, CLSP_TTEST, CLSP_CV_ALPHA, CLSP_SUMMARY.
o = opts_(struct('reset', false, 'threshold', 0), varargin, 'clsp_corr');
helpers_('fitted', model, 'corr');
helpers_('flag', o.reset, 'reset');
if ~(isnumeric(o.threshold) && isscalar(o.threshold) && ...
        isreal(o.threshold) && isfinite(o.threshold))
    error('mclsp:input', 'threshold must be a finite number.');
end
k = model.C_idx(1); p = model.C_idx(2);
C = model.A(1:k, :);
nrm = helpers_('col_norms', C.');                      % (range-safe)
G = (C ./ nrm) * (C ./ nrm).';                         % cosines of the rows
% (RMSA) Total RMSA (no pair of rows: NaN)
if isempty(model.rmsa) || o.reset
    if k < 2
        model.rmsa = NaN;
    else
        model.rmsa = sqrt(sum(G(triu(true(k), 1)).^2) * 2 / k / (k - 1));
    end
end
% (RMSA) Row-wise RMSA and the changes of kappa, NRMSE and the norms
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
        % (range-safe norms; of x, the Frobenius norm)
        model.rmsa_dzhat(i)   = helpers_('norm2', tmp.zhat) - ...
                                helpers_('norm2', model.zhat);
        model.rmsa_dz(i)      = helpers_('norm2', tmp.z) - ...
                                helpers_('norm2', model.z);
        model.rmsa_dx(i)      = helpers_('norm2', tmp.x) - ...
                                helpers_('norm2', model.x);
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
