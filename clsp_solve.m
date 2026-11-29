function model = clsp_solve(model, varargin)
%CLSP_SOLVE Refit a CLSP model.
%   MODEL = CLSP_SOLVE(MODEL, 'Name', Value, ...) refits MODEL with the
%   options of CLSP. Without 'C', 'M' and ('m', 'p'), the stored
%   specification (A without Q) is reused, with a new 'b' if given; the
%   options that are not given keep their stored values (the refits of
%   CLSP_CORR and CLSP_TTEST use the fitted settings).
%
%   Example:
%     model = clsp('C', [1 2; 0 1], 'M', [1 1], 'b', [3 1 2]);
%     model = clsp_solve(model, 'b', [1 1 1]);
%
%   See also CLSP.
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
