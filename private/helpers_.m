function varargout = helpers_(name, varargin)
% HELPERS_ Numerical helpers of mclsp (one file for all, called by name):
%   helpers_('pinv', X)          Moore-Penrose pseudoinverse (scipy cutoff)
%   helpers_('lstsq', A, b)      minimum-norm least squares (cutoff of pinv)
%   helpers_('svd', X)           thin SVD [U, s, V] of a possibly empty X
%   helpers_('null', X)          orthonormal basis of the null space of X
%   helpers_('cond', X, tol)     spectral condition number (cutoff tol)
%   helpers_('norm2', x)         ||x||_2 (Frobenius) without overflow or
%                                underflow (scaled by a power of 2)
%   helpers_('col_norms', A)     range-safe Euclidean norms of the columns
%   helpers_('std', x)           range-safe population SD (0 if constant)
%   helpers_('rms', x)           range-safe sqrt(mean(x.^2))
%   helpers_('nrmse', res, b)    ||res|| / sqrt(n) / sd(b), population sd
%                                (Inf if sd(b) = 0), range-safe
%   helpers_('r2', res, b)       R^2 of the M rows (NaN if sd(b) = 0),
%                                range-safe
%   helpers_('in_Z', Z, u)       Z*u (a 0/1 mask if Z is diagonal)
%   helpers_('isdiag', Z, tol)   Z is diagonal up to tol
%   helpers_('cmax0', X)         largest entry of each column, at least 0
%   helpers_('rmax0', X)         largest entry of each row, at least 0
%   helpers_('toolbox', f)       the toolbox solver f with optimoptions
%   helpers_('fit_solver', model, alpha)  the requested solver for a refit
%   helpers_('sd', v)            sample SD (NaN for fewer than 2 values)
%   helpers_('fmt', x)           a number for messages (%.3e)
%   helpers_('rowmajor', v, m, p) v as an m x p matrix, row by row
%   helpers_('fitted', model, f) error unless model is a fitted CLSP model
%   helpers_('show', v)          a value of any type for messages
%   helpers_('flag', v, name)    error unless v is true or false
%   helpers_('seed', v)          error unless v is an integer in [0, 2^32)
switch name
    case 'pinv'
        X = varargin{1};
        [U, s, V] = svd_(X);
        k = s > max(size(X)) * eps * max([s; 0]);
        varargout{1} = (V(:, k) ./ reshape(s(k), 1, [])) * U(:, k).';
    case 'lstsq'
        A = varargin{1}; b = varargin{2};
        [U, s, V] = svd_(A);
        k = s > max(size(A)) * eps * max([s; 0]);
        s_k = reshape(s(k), [], 1);                    % (0 x 1 if none)
        varargout{1} = V(:, k) * ((U(:, k).' * b) ./ s_k);
    case 'svd'
        [varargout{1}, varargout{2}, varargout{3}] = svd_(varargin{1});
    case 'null'
        X = varargin{1};
        n = size(X, 2);
        if size(X, 1) == 0 || n == 0
            varargout{1} = eye(n);
            return;
        end
        [~, S, V] = svd(X);                            % full V
        s = diag(S);
        if size(X, 1) == 1, s = S(1); end              % (a 1 x n S)
        num = sum(s > max(s) * max(size(X)) * eps);
        varargout{1} = V(:, num + 1:n);
    case 'cond'
        X = varargin{1};
        tol = varargin{2};
        if isempty(tol), tol = 1e-14; end
        if size(X, 1) == 0 || size(X, 2) == 0
            varargout{1} = NaN;
            return;
        end
        s = svd(X);
        smax = max(s);
        s = s(s > tol * smax);
        if isempty(s)
            varargout{1} = NaN;
        else
            varargout{1} = smax / min(s);
        end
    case 'norm2'
        varargout{1} = norm2_(varargin{1});
    case 'col_norms'
        A = varargin{1};
        c = zeros(size(A, 2), 1);
        for j = 1:size(A, 2), c(j) = norm2_(A(:, j)); end
        varargout{1} = c;
    case 'std'
        varargout{1} = std_(varargin{1});
    case 'rms'
        x = abs(varargin{1}(:));
        if isempty(x), varargout{1} = NaN; return; end
        k = exp2_(max(x));
        varargout{1} = pow2(sqrt(sum(pow2(x, -k).^2) / numel(x)), k);
    case 'nrmse'
        res = varargin{1}; b = varargin{2};
        sdb = std_(b);
        if sdb > 0
            varargout{1} = norm2_(res) / sqrt(numel(b)) / sdb;
        else
            varargout{1} = Inf;
        end
    case 'r2'
        % b and res divided by one power of 2 (of their largest entry), so
        % that neither the mean of b nor the squares overflow (exact)
        res = varargin{1}(:); b = varargin{2}(:);
        if ~(std_(b) > 0), varargout{1} = NaN; return; end
        k = exp2_(max([abs(b); abs(res)]));
        b_s = pow2(b, -k); r_s = pow2(res, -k);
        varargout{1} = 1 - sum(r_s.^2) / sum((b_s - sum(b_s) / numel(b_s)).^2);
    case 'in_Z'
        Z = varargin{1}; u = varargin{2};
        if isequal(Z, diag(diag(Z)))           % diagonal: a 0/1 mask
            u(diag(Z) <= 0.5) = 0;
            varargout{1} = u;
        else
            varargout{1} = Z * u;
        end
    case 'isdiag'
        Z = varargin{1}; tol = varargin{2};
        D = diag(diag(Z));
        varargout{1} = all(abs(Z(:) - D(:)) <= tol + 1e-5 * abs(D(:)));
    case 'cmax0'
        X = varargin{1};
        if size(X, 1) == 0
            varargout{1} = zeros(size(X, 2), 1);
        else
            varargout{1} = max(max(X, [], 1).', 0);
        end
    case 'rmax0'
        X = varargin{1};
        if size(X, 2) == 0
            varargout{1} = zeros(size(X, 1), 1);
        else
            varargout{1} = max(max(X, [], 2), 0);
        end
    case 'toolbox'
        % the solver f of the Optimization Toolbox with its optimoptions
        % (GNU Octave's optim package has quadprog/lsqlin/linprog, but
        % other signatures and no optimoptions)
        f = varargin{1};
        varargout{1} = exist(f, 'file') == 2 && ...
                       exist('optimoptions') ~= 0;     %#ok<EXIST>
    case 'fit_solver'
        model = varargin{1}; alpha = varargin{2};
        s = [];
        if isfield(model.solver_args, 'solver')
            s = model.solver_args.solver;
            if (strcmp(s, 'LINPROG') && alpha ~= 0) || ...
                    (strcmp(s, 'DUAL NEWTON') && alpha ~= 1)
                s = [];
            end
        end
        varargout{1} = s;
    case 'sd'
        v = varargin{1};
        if numel(v) < 2
            varargout{1} = NaN;
        else
            varargout{1} = std(v);
        end
    case 'fmt'
        varargout{1} = sprintf('%.3e', varargin{1});
    case 'rowmajor'
        v = varargin{1}; m = varargin{2}; p = varargin{3};
        if isempty(p), p = 1; end
        if isempty(m), m = numel(v) / p; end
        varargout{1} = reshape(v(:), p, m).';
    case 'fitted'
        model = varargin{1};
        if ~(isstruct(model) && isscalar(model) && ...
                all(isfield(model, fieldnames(model_()))) && ...
                isnumeric(model.z) && ~isempty(model.z))
            error('mclsp:input', '%s() requires a fitted model.', varargin{2});
        end
    case 'show'
        varargout{1} = show_(varargin{1});
    case 'flag'
        v = varargin{1};
        if ~(isscalar(v) && (islogical(v) || (isnumeric(v) && isreal(v) && ...
                (v == 0 || v == 1))))
            error('mclsp:input', '%s must be true or false, got %s.', ...
                  varargin{2}, show_(v));
        end
    case 'seed'
        v = varargin{1};
        if ~(isnumeric(v) && isscalar(v) && isreal(v) && isfinite(v) && ...
                v >= 0 && v <= 2^32 - 1 && v == round(v))
            error('mclsp:input', ['seed must be empty or an integer in ' ...
                  '[0, 2^32 - 1], got %s.'], show_(v));
        end
    otherwise
        error('mclsp:internal', 'unknown helper %s', name);
end
end

function [U, s, V] = svd_(X)
% thin SVD of a possibly empty matrix (s a column)
if size(X, 1) == 0 || size(X, 2) == 0
    U = zeros(size(X, 1), 0); s = zeros(0, 1); V = zeros(size(X, 2), 0);
    return;
end
[U, S, V] = svd(X, 'econ');
s = diag(S);
end

function k = exp2_(m)
% exponent e of m = f*2^e, 0.5 <= |f| < 1 (0 for 0 or a non-finite m)
if isfinite(m) && m ~= 0
    [~, k] = log2(m);
else
    k = 0;
end
end

function v = norm2_(x)
% ||x||_2 without overflow or underflow: x is scaled by the power of 2 of
% its largest entry (exact, so that a norm in the usual range equals
% sqrt(sum(x.^2)))
if isempty(x), v = 0; return; end
a = abs(x(:));
k = exp2_(max(a));
v = pow2(sqrt(sum(pow2(a, -k).^2)), k);
end

function s = std_(x)
% population SD without overflow or underflow (scaled as in norm2_); 0 if
% x is empty or its entries are exactly equal (finite): the mean of e.g.
% three entries of 0.1 can round, and its SD is 0, not 1.4e-17
x = x(:);
if isempty(x) || (all(isfinite(x)) && all(x == x(1)))
    s = 0;
    return;
end
k = exp2_(max(abs(x)));
y = pow2(x, -k);
s = pow2(sqrt(sum((y - sum(y) / numel(y)).^2) / numel(y)), k);
end

function s = show_(v)
% a value for messages: numbers and text as given, other types by class
if (isnumeric(v) || islogical(v)) && numel(v) <= 10 && ismatrix(v)
    s = mat2str(v);
elseif ischar(v) && size(v, 1) <= 1
    s = ['''' v ''''];
else
    s = sprintf('a %s of size %s', class(v), mat2str(size(v)));
end
end
% an extra line to even the total number
