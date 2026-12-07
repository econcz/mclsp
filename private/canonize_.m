function model = canonize_(model, problem, C, S, M, b, m, p, i, j, ...
                           zero_diagonal)
% CANONIZE_ Construct A = [C | S; M | Q], C_idx, S_idx, b and the spec.
%   AP (TM) problems ('ap' or 'tm' in `problem`): C holds the sums of groups
%   of i rows and j columns of X (m x p, row by row) and a user C;
%   zero_diagonal adds the soft model rows x_kk = 0 to M (zeros to b).
%   CMLS (RP) problems need C and M; general problems C and/or M.
if ~ischar(problem)
    error('mclsp:input', 'problem must be a string.');
end
spec = struct('problem', problem, 'C', C, 'S', S, 'M', M, 'm', m, ...
              'p', p, 'i', i, 'j', j, 'zero_diagonal', zero_diagonal);
if iscell(b)                                           % {}: not provided
    error('mclsp:input', 'Right-hand side vector b must be provided.');
end
if ~(isnumeric(b) || islogical(b)) || ~isreal(b)
    error('mclsp:input', 'b must be a real numeric vector.');
end
if ~isempty(b) && min(size(b)) > 1
    error('mclsp:input', 'b must have at most 1 dimension, got 2.');
end
b = full(double(b(:)));                                % sparse: as dense
C = matrix_(C, 'C');
S = matrix_(S, 'S');
M = matrix_(M, 'M');
lp = lower(problem);
is_ap = ~isempty(strfind(lp, 'ap')) || ~isempty(strfind(lp, 'tm'));
% (A) Option 1. AP (TM) problems with an optional zero diagonal
if is_ap
    if isempty(m) || isempty(p)
        error('mclsp:input', 'Both m and p must be specified.');
    end
    m = whole_(m, 'm'); p = whole_(p, 'p');
    i = whole_(i, 'i'); j = whole_(j, 'j');
    if mod(m, i) ~= 0
        error('mclsp:input', 'm = %d must be divisible by i = %d.', m, i);
    end
    if mod(p, j) ~= 0
        error('mclsp:input', 'p = %d must be divisible by j = %d.', p, j);
    end
    spec.m = m; spec.p = p;
    % the C block by Kronecker products (row-major cells)
    row_groups = kron(kron(eye(m / i), ones(1, i)), ones(1, p));
    col_groups = kron(ones(1, m), kron(eye(p / j), ones(1, j)));
    if ~isempty(C) && size(C, 2) ~= size(row_groups, 2)
        error('mclsp:input', 'C must have %d columns.', size(row_groups, 2));
    end
    C = [row_groups; col_groups; C];
    % soft model rows x_kk = 0, all rows kept (least-squares rows)
    if zero_diagonal
        M_diag = zeros(min(m, p), m * p);
        for k = 1:min(m, p)
            M_diag(k, (k - 1) * p + k) = 1;
        end
        % b holds the C and M rows only; the zeros are appended here
        n_rhs = size(C, 1) + size(M, 1) * ~isempty(M);
        if numel(b) ~= n_rhs
            error('mclsp:input', ['b must have %d rows (C and M; the %d ' ...
                  'zero-diagonal rows are appended), got %d.'], n_rhs, ...
                  min(m, p), numel(b));
        end
        if isempty(M)
            b = [b(1:min(size(C, 1), numel(b))); zeros(min(m, p), 1)];
            M = M_diag;
        else
            b = [b; zeros(min(m, p), 1)];
            M = [M; M_diag];
        end
    end
end
% (A) Option 2. CMLS and RP problems
if (~isempty(strfind(lp, 'cmls')) || ~isempty(strfind(lp, 'rp'))) && ...
        (isempty(C) || isempty(M))
    error('mclsp:input', 'Both C and M must be provided.');
end
% (A) Option 3. General problems
if isempty(C) && isempty(M) && size(C, 2) == 0 && size(M, 2) == 0
    error('mclsp:input', 'At least one of C or M must be provided.');
end
% (A) Convert missing blocks to conformable zero matrices
if size(C, 2) > 0 || size(C, 1) > 0, n_col = size(C, 2);
else, n_col = size(M, 2); end
if isempty(C), C = zeros(0, n_col); end
if isempty(M), M = zeros(0, n_col); end
if isempty(S), S = zeros(size(C, 1), 0); end
Q = zeros(size(M, 1), 0);
if size(C, 1) ~= size(S, 1)
    error('mclsp:input', ['C and S must have the same number of rows: ' ...
          '%d vs %d.'], size(C, 1), size(S, 1));
end
if size(C, 2) ~= size(M, 2)
    error('mclsp:input', ['C and M must have the same number of ' ...
          'columns: %d vs %d.'], size(C, 2), size(M, 2));
end
% (spec) m, p of other problems only shape x: m*p = number of columns
if ~is_ap
    if ~isempty(m), m = whole_(m, 'm'); end
    if ~isempty(p), p = whole_(p, 'p'); end
    n_mp = 1;
    if ~isempty(m), n_mp = n_mp * m; end
    if ~isempty(p), n_mp = n_mp * p; end
    if mod(n_col, n_mp) ~= 0 || (~isempty(m) && ~isempty(p) && n_mp ~= n_col)
        error('mclsp:input', ['m = %s and p = %s do not match the %d ' ...
              'columns of C and M (x is m x p).'], num2str_(m), ...
              num2str_(p), n_col);
    end
    spec.m = m; spec.p = p;
end
% (A) Pad C and Q with zeros and set A, C_idx, S_idx
A = [C, S, zeros(size(C, 1), size(Q, 2)); M, zeros(size(M, 1), size(S, 2)), Q];
if size(A, 1) ~= numel(b)
    error('mclsp:input', ['The matrix A and vector b must have the same ' ...
          'number of rows: A has %d, but b has %d.'], size(A, 1), numel(b));
end
if ~(all(isfinite(A(:))) && all(isfinite(b)))
    error('mclsp:input', 'C, S, M, Q and b must be finite (no NaN or inf).');
end
model.A      = A;
model.b      = b;
model.C_idx  = [size(C, 1), size(C, 2)];
model.S_idx  = [size(C, 2) + 1, size(C, 2) + size(S, 2)];
model.A_base = A;
model.spec   = spec;
end

function X = matrix_(X, name)
% a real matrix (a scalar is 1 x 1; a vector would be ambiguous)
if isempty(X)
    X = full(double(X));
    return;
end
if ~(isnumeric(X) || islogical(X)) || ~isreal(X)
    error('mclsp:input', '%s must be a real numeric matrix.', name);
end
if ndims(X) > 2
    error('mclsp:input', '%s must have at most 2 dimensions.', name);
end
X = full(double(X));                                   % sparse: as dense
end

function v = whole_(v, name)
if ~(isnumeric(v) && isscalar(v) && isreal(v) && isfinite(v) && v >= 1 ...
        && v == round(v))
    error('mclsp:input', '%s must be a positive whole number.', name);
end
v = double(v);
end

function s = num2str_(v)
if isempty(v), s = '[]'; else, s = sprintf('%d', v); end
end
% an extra line to even the total number
