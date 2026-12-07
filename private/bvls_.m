function [z, fixed, fixed_at, status, e_z] = bvls_(A, b, lb, ub, free, ...
                                                   tolerance, limit, U, ...
                                                   noise, s_x)
% BVLS_ min ||b - A*z||_2 subject to lb <= z <= ub (bounded-variable least
% squares, Lawson-Hanson in the bounded form of Stark and Parker).
%   Each pass solves the least-squares problem on the free columns (in the
%   basis U of the range of A, refined once in the rows of A), steps toward
%   it up to the first blocking bound and releases the fixed component with
%   the largest KKT violation above the rounding level of its gradient. The
%   result is verified by the KKT conditions, each component against the
%   scale of the terms of its own gradient (also at a cycle). A cycle at a
%   point that fails the verification, `limit` passes or a failed
%   verification switch to the lsqlin BVLS (bvls_fallback_) with a warning;
%   if it fails too, the last feasible point is kept with a warning.
%   `free` marks the components in the subspace of Z. The bound tolerance
%   is componentwise: tolerance times the size of z_j in its smallest row,
%   min_i (|A|*|z| + |b|)_i / |a_ij| at the least-squares step (0 in no
%   row), at least the rounding level of its rows, min_i e_i(z) / |a_ij|; a
%   step beyond a bound by more than it is interpolated to the first
%   blocking bound; within it, the step is clipped, and a component whose
%   clip changes a row of A*z by more than its rounding level is fixed there
%   and the free set solved again. noise: |U_k|*S_k*|V_k|' of a truncated A
%   (singular values discarded; [] if A is not truncated). s_x: the scale of
%   the columns of the lsqlin fallback (one value per component).
n   = size(A, 2);
b   = b(:);
var = free & (lb < ub);                                % movable components
fs  = var & (isinf(lb) | isinf(ub) | ((lb < 0) & (ub > 0)));   % free set
z   = free .* min(max(zeros(n, 1), lb), ub);
z(~free) = 0;
for j = 1:n                                            % feasible start
    if var(j) && ~fs(j)
        if abs(lb(j)) <= abs(ub(j)), z(j) = lb(j); else, z(j) = ub(j); end
    end
end
fixed_at = double(free & ~fs);
ep   = eps;
xmin = realmin;
% column lengths (range-safe) and their ratio to the longest column: the
% gradient per unit length of column j, w_j = ||a_j||_2 / max_k ||a_k||_2
% (a short column with a small raw gradient can still fit b)
c_n   = helpers_('col_norms', A);
c_max = max([c_n; xmin]);
c_w   = (c_n > 0) .* (c_n / c_max) + (c_n <= 0);
% every tolerance per component or row, in its own terms: t_r(z), the
% terms of each row of A*z - b, |A|*|z| + |b|, and e_r(z), their rounding
% level, 10*eps*((n_i + 1)*t_r(z)_i + (|A|*sigma(z))_i) plus the noise of a
% truncated A, 30*eps*(noise*|z|)_i (n_i: the entries of row i above the
% noise of A; sigma_j: the size of z_j in its largest row, max_i
% t_r(z)_i / |a_ij| over the entries above sqrt(eps) of the largest of
% column j); a fixed component is released above the rounding level of its
% gradient, f_j = (|A|'*e_r(z))_j / w_j, and z is accepted if every
% violation is <= tol_j = max(tolerance*(|A|'*t_r(z))_j / w_j, f_j)
A_abs = abs(A);
a_pos = A_abs > 0;
A_one = A_abs; A_one(~a_pos) = 1;
a_big = A_abs > max([size(A), 0]) * ep * max([A_abs(:); 0]);
n_r   = sum(a_big, 2) + 1;
a_sig = A_abs > sqrt(ep) * helpers_('cmax0', A_abs).';
A_sig = A_abs; A_sig(~a_sig) = 1;
c_wt  = c_w;
    function t = t_r(v)
        t = A_abs * abs(v) + abs(b);
    end
    function s = sig(v)
        R = t_r(v) ./ A_sig;
        R(~a_sig) = 0;
        s = helpers_('cmax0', R);
    end
    function e = e_r(v)
        e = 10 * ep * (n_r .* t_r(v) + A_abs * sig(v));
        if ~isempty(noise), e = e + 30 * ep * (noise * abs(v)); end
    end
    function f = f_j(v)
        f = (A_abs.' * e_r(v)) ./ c_wt;
    end
    function t = tol_j(v)
        t = max(max(tolerance * (A_abs.' * t_r(v)) ./ c_wt, f_j(v)), xmin);
    end
    function m = min_r(v)
        R = v ./ A_one;                                % (v: one per row)
        R(~a_pos) = Inf;
        if size(R, 1) == 0, m = Inf(n, 1); else, m = min(R, [], 1).'; end
        m(~isfinite(m)) = 0;
    end
    function t = t_b(v)
        t = max(tolerance * min_r(t_r(v)), min_r(e_r(v)));
    end
    function g = g_w(v)
        g = (A.' * (A * v - b)) ./ c_wt;
    end
    function e = v_kkt(v, g)
        e = abs(g);
        lo_ = v <= lb;
        hi_ = v >= ub & ~lo_;
        e(lo_) = -g(lo_);
        e(hi_) = g(hi_);
        e(~var) = 0;
    end
    function r = r_kkt(v, g)
        r = max([v_kkt(v, g) ./ tol_j(v); 0]);         % <= 1: accepted
    end
visited = {};
reason  = 'iteration_limit';
broke   = false;
k_rel   = 0;
n_pass  = 0;
for n_pass = 1:max(1, limit)
    while any(fs)                                      % least-squares step
        zs  = z;
        P_F = helpers_('pinv', U.' * A(:, fs));
        rhs = b - A(:, ~fs) * reshape(z(~fs), [], 1);
        zs(fs) = refine_(A(:, fs), rhs, @(r) P_F * (U.' * r));
        tb  = t_b(zs);
        lo  = fs & (zs < lb - tb);
        hi  = fs & (zs > ub + tb);
        if ~any(lo | hi)
            % within tol_b of a bound: clipped; if the clip changes a row of
            % A*z by more than its rounding level, |a_ij|*|zs_j - bound| >
            % e_r(zs)_i, also fixed there, and the free set is solved again
            d_z = max(max(lb - zs, zs - ub), 0);
            out = fs & any((A_abs .* d_z.') > e_r(zs), 1).';
            z(fs) = min(max(zs(fs), lb(fs)), ub(fs));
            if ~any(out), break; end
            fs(out) = false;
            fixed_at(out) = n_pass;
            continue;
        end
        t = Inf(n, 1);
        t(lo) = (lb(lo) - z(lo)) ./ (zs(lo) - z(lo));
        t(hi) = (ub(hi) - z(hi)) ./ (zs(hi) - z(hi));
        t_min = max(0, min(t));
        hit = t <= t_min + tolerance;                  % blocking bounds
        z(fs) = min(max(z(fs) + t_min * (zs(fs) - z(fs)), lb(fs)), ub(fs));
        z(hit & lo) = lb(hit & lo);
        z(hit & hi) = ub(hit & hi);
        fs(hit) = false;
        fixed_at(hit) = n_pass;
    end
    % KKT conditions with the column-weighted gradient, else release the
    % largest violation above the rounding level
    g   = g_w(z);
    kkt = -Inf(n, 1);
    at_lb = var & ~fs & (z == lb);
    at_ub = var & ~fs & (z == ub) & ~at_lb;
    kkt(at_lb) = -g(at_lb);
    kkt(at_ub) =  g(at_ub);
    f_z = f_j(z);
    if ~any(kkt > f_z)
        e_z = max([v_kkt(z, g); 0]);                   % full KKT check
        r_z = r_kkt(z, g);
        if r_z <= 1
            fixed  = free & ~fs;
            status = 'converged';
            return;
        end
        reason = sprintf(['KKT error %.3e, %.3g times its componentwise ' ...
                          'tolerance'], e_z, r_z);
        broke = true;
        break;
    end
    v_rel = kkt; v_rel(~(kkt > f_z)) = -Inf;
    [~, k_rel] = max(v_rel);
    fs(k_rel) = true;
    fixed_at(k_rel) = 0;
    zk = z; zk(fs) = 0;
    % %.17g identifies every non-NaN double exactly (also -0) and, unlike
    % MATLAB's %bx, is accepted by GNU Octave
    key = [sprintf('%d', fs), ',', sprintf('%.17g,', zk)];
    if any(strcmp(visited, key))
        reason = 'cycle';
        fs(k_rel) = false;                             % last feasible point
        fixed_at(k_rel) = n_pass;
        if r_kkt(z, g) <= 1                            % accepted as above
            fixed  = free & ~fs;
            status = 'converged';
            e_z    = max([v_kkt(z, g); 0]);
            return;
        end
        broke = true;
        break;
    end
    visited{end + 1} = key;                            %#ok<AGROW>
end
if ~broke && k_rel > 0
    fs(k_rel) = false;                                 % last feasible point
    fixed_at(k_rel) = n_pass;
end
e_z = max([v_kkt(z, g_w(z)); 0]);
% fallback: lsqlin bounded least squares on the movable components (scipy's
% BVLS in pyclsp, CVXR's CLARABEL in rclsp), in the column scale s_x
msg = '';
try
    iv  = find(var);
    rhs = b - A(:, ~var) * reshape(z(~var), [], 1);
    [xf, active] = bvls_fallback_(A(:, var), rhs, lb(var), ub(var), ...
                                  tolerance, U, s_x(var));
    z_s = z;
    z_s(var) = min(max(xf, lb(var)), ub(var));
    g_s = g_w(z_s);
    e_s = max([v_kkt(z_s, g_s); 0]);
    r_s = r_kkt(z_s, g_s);
    if r_s > 1
        error('mclsp:internal', ['KKT error %.3e, %.3g times its ' ...
              'componentwise tolerance'], e_s, r_s);
    end
    fixed = free & ~var;
    fixed(iv(active ~= 0)) = true;
    fixed_at(fixed & fixed_at == 0) = n_pass + 1;
    fixed_at(~fixed) = 0;
    warning('mclsp:warn', ['Bounded least-squares active set did not ' ...
            'converge (%s); using lsqlin BVLS'], reason);
    z = z_s; e_z = e_s;
    status = 'bvls fallback';
    return;
catch err
    msg = err.message;
end
warning('mclsp:warn', ['Bounded least-squares active set did not converge ' ...
        '(%s; lsqlin BVLS: %s); the last feasible estimate is kept'], ...
        reason, msg);
fixed  = free & ~fs;
status = ['not converged: ' reason];
end

function [x, active] = bvls_fallback_(A, b, lb, ub, tolerance, U, s_x)
% bounded least squares by lsqlin (interior-point, tolerances of 1e-12),
% snapped to the bounds and re-solved on the free set; returns the estimate
% and its active mask. Solved in v = x / s_x (s_x: the scale of each
% column, from the solve max|b| / max|A*Z| divided by d; a uniform
% s_x >= 1 is replaced by 1) with the rows divided by f_r, so that the
% absolute tolerances apply to an order-1 problem; a component within
% tolerance*max(s_x_j, |x_j|) of a bound, in its own size, is snapped to it
if ~helpers_('toolbox', 'lsqlin')
    error('mclsp:internal', 'lsqlin (Optimization Toolbox) is not available');
end
n = size(A, 2);
s_x = s_x(:);
s_x(~isfinite(s_x) | s_x <= 0) = 1;
if n > 0 && all(abs(s_x - s_x(1)) <= 1e-12 * s_x(1)) && s_x(1) >= 1
    s_x = ones(n, 1);
end
As  = A .* s_x.';
f_r = max(helpers_('norm2', b), helpers_('norm2', As));
if ~isfinite(f_r) || f_r <= 0 || (f_r >= 1 && all(s_x == 1)), f_r = 1; end
opts = optimoptions('lsqlin', 'Display', 'off', 'Algorithm', ...
                    'interior-point', 'OptimalityTolerance', 1e-12, ...
                    'ConstraintTolerance', 1e-12, 'MaxIterations', 500);
ws = warning('off', 'all');                            % (not passed on)
c_w = onCleanup(@() warning(ws));
[v, ~, ~, flag] = lsqlin(As / f_r, b / f_r, [], [], [], [], lb ./ s_x, ...
                         ub ./ s_x, [], opts);
if flag <= 0 || isempty(v)
    error('mclsp:internal', 'lsqlin exit flag %d', flag);
end
x = min(max(s_x .* v, lb), ub);
tol_x = tolerance * max(s_x, abs(x));
at_lb = isfinite(lb) & (x - lb <= tol_x);
at_ub = isfinite(ub) & (ub - x <= tol_x) & ~at_lb;
x(at_lb) = lb(at_lb); x(at_ub) = ub(at_ub);
F = ~(at_lb | at_ub);
if any(F)                                              % exact free part
    x_r = x;
    x_r(F) = helpers_('lstsq', U.' * A(:, F), ...
                      U.' * (b - A(:, ~F) * reshape(x(~F), [], 1)));
    if all(isfinite(x_r)) && all(x_r(F) >= lb(F) - tol_x(F)) && ...
            all(x_r(F) <= ub(F) + tol_x(F))
        x = min(max(x_r, lb), ub);
    end
end
active = zeros(n, 1);
active(isfinite(lb) & x == lb) = -1;
active(isfinite(ub) & x == ub & active == 0) = 1;
end
% an extra line to even the total number
