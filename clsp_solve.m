function model = clsp_solve(model, varargin)
%CLSP_SOLVE Refit a CLSP model.
%   MODEL = CLSP_SOLVE(MODEL, 'Name', Value, ...) refits MODEL with the
%   options of CLSP and returns the refitted model (the counterpart of
%   pyclsp's solve() on an existing object and of a new call of clsp() in
%   rclsp).
%
%   Syntax
%
%     model = clsp_solve(model, 'Name', Value, ...)
%
%   Arguments
%
%     model : struct
%       A model returned by CLSP (or by CLSP_SOLVE, CLSP_CORR, CLSP_TTEST
%       or CLSP_CV_ALPHA); else an mclsp:input error ("clsp_solve()
%       requires a CLSP model.").
%     'Name', Value : the options of CLSP ('problem', 'C', 'S', 'M', 'b',
%       'm', 'p', 'i', 'j', 'zero_diagonal', 'r', 'Z', 'rcond',
%       'tolerance', 'iteration_limit', 'final', 'alpha',
%       'cond_tolerance', 'bounds', 'slack_sign', 'scale', 'solver').
%
%   Details
%
%   - Specification. With 'C', 'M' or ('m', 'p'), the design matrix is
%     built anew and 'b' is required. Without them, the stored
%     specification (A_base, i.e. A without Q) is reused, with a new 'b'
%     if given (it must have as many rows as A).
%   - Stored settings. final, rcond, tolerance, iteration_limit, Z,
%     bounds, slack_sign and scale keep their stored values when they are
%     not given (or given as []); 'bounds', [-Inf Inf] gives the results
%     of no bounds.
%   - Defaults. alpha (1), cond_tolerance (the internal cutoff 1e-14), r
%     (1) and solver (the default solvers) return to their defaults unless
%     given, and solver_args is replaced accordingly.
%   - Diagnostics. The results of CLSP_CORR, CLSP_TTEST and CLSP_CV_ALPHA
%     stored in the model are cleared, so that they are recomputed for
%     the new fit.
%   - Failure. MATLAB structs are values: a failed refit (an error)
%     returns nothing, and the model passed in is unchanged.
%   The diagnostics refit copies of the model with the fitted settings,
%   cond_tolerance and the solver of the fit (solver_args) included;
%   CLSP_CV_ALPHA(model, 'refit', true) refits the model itself with the
%   selected alpha.
%
%   Returns
%
%   The refitted model (see CLSP for its fields). The errors and warnings
%   are those of CLSP.
%
%   Examples
%
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, ...
%                  'b', [6 5 6 3 6 8], 'bounds', [0 Inf]);
%     model = clsp_solve(model, 'b', [6 5 6 4 6 7]);   % new totals
%     model = clsp_solve(model, 'bounds', [-Inf Inf]); % without bounds
%     disp(model.x); disp(model.status.final)
%
%   See also CLSP, CLSP_CORR, CLSP_TTEST, CLSP_CV_ALPHA, CLSP_SUMMARY.
if ~isstruct(model) || ~isfield(model, 'A_base')
    error('mclsp:input', 'clsp_solve() requires a CLSP model.');
end
d = struct('problem', '', 'C', [], 'S', [], 'M', [], 'b', {{}}, ...
           'm', [], 'p', [], 'i', 1, 'j', 1, 'zero_diagonal', false, ...
           'r', 1, 'Z', [], 'rcond', [], 'tolerance', [], ...
           'iteration_limit', [], 'final', [], 'alpha', [], ...
           'cond_tolerance', [], 'bounds', [], 'slack_sign', [], ...
           'scale', [], 'solver', []);
model = solve_core_(model, opts_(d, varargin, 'clsp_solve'));
end
% an extra line to even the total number
