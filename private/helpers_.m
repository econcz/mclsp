function varargout = helpers_(name, varargin)
% HELPERS_ Numerical helpers of mclsp (one file for all, called by name):
%   helpers_('pinv', X)          Moore-Penrose pseudoinverse (scipy cutoff)
%   helpers_('cond', X, tol)     spectral condition number (cutoff tol)
%   helpers_('nrmse', res, b)    NRMSE = ||res|| / sqrt(n) / sd(b) (Inf)
%   helpers_('r2', res, b)       R^2 of the M rows (NaN if sd(b) = 0)
%   helpers_('in_Z', Z, u)       u in the subspace of Z
%   helpers_('isdiag', Z, tol)   Z is diagonal up to tol
%   helpers_('sd', v)            sample SD (NaN for fewer than 2 values)
%   helpers_('fmt', x)           a number for messages (%.3e)
%   helpers_('rowmajor', v, m, p) v as an m x p matrix stored row by row
%   helpers_('fitted', model, f) error unless model is a fitted CLSP model
%   helpers_('show', v)          a value of any type for messages
%   helpers_('flag', v, name)    error unless v is true or false
%   helpers_('seed', v)          error unless v is an integer in [0, 2^32)
switch name
    case 'pinv'
        X = varargin{1};
        if isempty(X)
            varargout{1} = zeros(size(X, 2), size(X, 1));
            return;
        end
        [U, S, V] = svd(X, 'econ');
        s = diag(S);
        k = s > max(size(X)) * eps * max([s; 0]);
        s_k = reshape(s(k), 1, []);                    % 1 x 0 if none kept
        varargout{1} = (V(:, k) ./ s_k) * U(:, k).';
    case 'cond'
        X = varargin{1};
        tol = varargin{2};
        if isempty(tol), tol = 1e-14; end
        if isempty(X) || size(X, 1) == 0 || size(X, 2) == 0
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
    case 'nrmse'
        res = varargin{1}; b = varargin{2};
        sdb = popsd_(b);
        if sdb > 0
            varargout{1} = norm(res) / sqrt(numel(b)) / sdb;
        else
            varargout{1} = Inf;
        end
    case 'r2'
        res = varargin{1}; b = varargin{2};
        if popsd_(b) > 0
            varargout{1} = 1 - norm(res)^2 / norm(b - mean(b))^2;
        else
            varargout{1} = NaN;
        end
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

function s = popsd_(x)
% population SD
if isempty(x)
    s = NaN;
else
    s = sqrt(mean((x(:) - mean(x(:))).^2));
end
end
