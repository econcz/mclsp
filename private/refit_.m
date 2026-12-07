function [tmp, fail] = refit_(tmp, model, alpha, solver)
% REFIT_ Refit `tmp` (its stored A_base and b) with the fitted settings of
% `model`: final, r_max, rcond, tolerance, iteration_limit, bounds,
% slack_sign, cond_tolerance and the solver of the fit (solver_args); Z and
% scale are those stored in `tmp`. alpha and the solver may be given; with
% solver = [], the solver of the fit is reused if it applies at alpha
% ('linprog' only at alpha = 0, 'dual newton' only at alpha = 1, quadprog
% at every alpha), else the default solvers are used. Its warnings are
% suppressed, and a failure (Step 1 not converged, Step 2 fallback) is
% returned as a reason ('' if it succeeded).
if nargin < 3, alpha = model.alpha; end
if nargin < 4 || isempty(solver)
    solver = helpers_('fit_solver', model, alpha);
end
o = struct('problem', '', 'C', [], 'S', [], 'M', [], 'b', {{}}, ...
           'm', [], 'p', [], 'i', 1, 'j', 1, 'zero_diagonal', false, ...
           'r', model.r_max, 'Z', [], 'rcond', model.rcond, ...
           'tolerance', model.tolerance, ...
           'iteration_limit', model.iteration_limit, 'final', model.final, ...
           'alpha', alpha, 'cond_tolerance', model.cond_tolerance, ...
           'bounds', model.bounds, 'slack_sign', model.slack_sign, ...
           'scale', [], 'solver', solver);
state = warning('off', 'mclsp:warn');
try
    tmp = solve_core_(tmp, o);
catch err
    warning(state);
    rethrow(err);
end
warning(state);
s = tmp.status;
fail = '';
if ~any(strcmp(s.step1, {'converged', 'bvls fallback'}))
    fail = ['step1: ' s.step1];
elseif strncmp(s.final, 'fallback', 8)
    fail = ['final: ' s.final];
end
end
% an extra line to even the total number
