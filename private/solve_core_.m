function model = solve_core_(model, o)
% SOLVE_CORE_ The two steps of CLSP (see clsp.m); `o` is the struct of
% options. Step 2, min (1 - alpha)*||u - u0||_1 + alpha*||u - u0||_2^2 s.t.
% A_k*u = w* and the bounds, is solved by quadprog (alpha > 0) or linprog
% (alpha = 0) of the Optimization Toolbox and verified; at alpha = 1, the
% default quadprog is retried with the exact dual semismooth Newton method
% and the solution is polished on its active set.
H = @helpers_;
% (rmsa), (nrmse_ttest) Reset previous diagnostics
for f = {'rmsa', 'rmsa_i', 'rmsa_dkappaC', 'rmsa_dkappaB', 'rmsa_dkappaA', ...
         'rmsa_dnrmse', 'rmsa_dzhat', 'rmsa_dz', 'rmsa_dx', 'nrmse_ttest'}
    model.(f{1}) = [];
end
model.rmsa_failures = 0;
model.nrmse_ttest_failures = 0;

% (controls) Scalar options, validated before any use
flags = {'final', 'slack_sign', 'scale', 'zero_diagonal'};
for k = 1:numel(flags)
    v = o.(flags{k});
    if ~(isempty(v) || (isscalar(v) && (islogical(v) || ...
            (isnumeric(v) && (v == 0 || v == 1)))))
        error('mclsp:input', '%s must be empty, true or false.', flags{k});
    end
end
if ~isempty(o.alpha) && isnumeric(o.alpha) && numel(o.alpha) > 1
    error('mclsp:input', ['alpha must be a single value in [0, 1]; ' ...
          'selection by NRMSE was removed in 5.0.0 - use clsp_cv_alpha.']);
end
if ~isempty(o.alpha) && ~(isnumeric(o.alpha) && isscalar(o.alpha) && ...
        isreal(o.alpha) && isfinite(o.alpha) && o.alpha >= 0 && o.alpha <= 1)
    error('mclsp:input', 'alpha must be a single value in [0, 1], got %s.', ...
          H('show', o.alpha));
end
if ~isempty(o.solver) && ~(ischar(o.solver) && ...
        any(strcmpi(o.solver, {'quadprog', 'linprog', 'dual newton'})))
    error('mclsp:input', ['solver must be empty, ''quadprog'', ' ...
          '''linprog'' or ''dual newton''.']);
end
if ~isempty(o.cond_tolerance) && ~(isnumeric(o.cond_tolerance) && ...
        isscalar(o.cond_tolerance) && isreal(o.cond_tolerance) && ...
        isfinite(o.cond_tolerance) && ...
        o.cond_tolerance >= 0 && o.cond_tolerance < 1)
    error('mclsp:input', ['cond_tolerance must be empty or a finite ' ...
          'number in [0, 1).']);
end
% kept for the refits of corr ([]: the internal cutoff)
model.cond_tolerance = double(o.cond_tolerance);

% (A), (b) Construct a conformable canonical form for the CLSP estimator
zd = ~isempty(o.zero_diagonal) && logical(o.zero_diagonal);
if ~isempty(o.C) || ~isempty(o.M) || (~isempty(o.m) && ~isempty(o.p)) || ...
        (isnumeric(o.C) && size(o.C, 2) > 0) || ...
        (isnumeric(o.M) && size(o.M, 2) > 0)
    model = canonize_(model, o.problem, o.C, o.S, o.M, o.b, o.m, o.p, ...
                      o.i, o.j, zd);
elseif isempty(model.A_base)
    error('mclsp:input', 'At least one of C, M, m, or p must be provided.');
elseif ~isempty(o.b)
    if ~((isnumeric(o.b) || islogical(o.b)) && isreal(o.b) && ...
            min(size(o.b)) <= 1)
        error('mclsp:input', 'b must be a real numeric vector.');
    end
    b = full(double(o.b(:)));
    if size(model.A_base, 1) ~= numel(b)
        error('mclsp:input', ['The matrix A and vector b must have the ' ...
              'same number of rows: A has %d, but b has %d.'], ...
              size(model.A_base, 1), numel(b));
    end
    model.b = b;
end
model.A = model.A_base;                                % A without Q
m = model.spec.m; p = model.spec.p;                    % dimensions of X
k = model.C_idx(1); n_x = model.C_idx(2);

% (zhat) (Iterated if r > 1) first-step estimate
r = o.r;
if ~(isnumeric(r) && isscalar(r) && isreal(r) && isfinite(r) && r >= 1 && ...
        r == round(r))
    error('mclsp:input', 'Number of refinement iterations r must be >= 1.');
end
n_col = size(model.A, 2);
if ~isempty(o.Z)
    if ~((isnumeric(o.Z) || islogical(o.Z)) && isreal(o.Z) && ismatrix(o.Z))
        error('mclsp:input', 'Z must be a real numeric matrix.');
    end
    model.Z = full(double(o.Z));
elseif isempty(model.Z)
    model.Z = eye(n_col);
else
    model.Z = model.Z(1:min(n_col, end), 1:min(n_col, end));
end
if ~(all(isfinite(model.A(:))) && all(isfinite(model.b)) && ...
        all(isfinite(model.Z(:))))
    error('mclsp:input', 'C, S, M, b and Z must be finite (no NaN or inf).');
end
if ~isempty(o.rcond)
    v = o.rcond;
    if ~(isscalar(v) && (islogical(v) || (isnumeric(v) && isreal(v) && ...
            isfinite(v) && ...
            v >= 0 && v < 1)))
        error('mclsp:input', ['rcond must be empty, true, false or a ' ...
              'finite number in [0, 1).']);
    end
    model.rcond = v;
end
if ~isempty(o.tolerance)
    v = o.tolerance;
    if ~(isnumeric(v) && isscalar(v) && isreal(v) && isfinite(v) && v > 0)
        error('mclsp:input', 'tolerance must be a finite positive number.');
    end
    model.tolerance = double(v);
end
if ~isempty(o.iteration_limit)
    v = o.iteration_limit;
    if ~(isnumeric(v) && isscalar(v) && isreal(v) && isfinite(v) && ...
            v >= 1 && v == round(v))
        error('mclsp:input', ['iteration_limit must be a positive whole ' ...
              'number.']);
    end
    model.iteration_limit = double(v);
end
if ~isempty(o.bounds),     model.bounds     = o.bounds; end
if ~isempty(o.slack_sign), model.slack_sign = logical(o.slack_sign); end
if ~isempty(o.scale),      model.scale      = logical(o.scale); end
tol = model.tolerance;
Z = model.Z;
if size(Z, 1) ~= size(Z, 2) || size(Z, 1) ~= n_col
    error('mclsp:input', ['Matrix Z must be symmetric, idempotent and ' ...
          'match the number of columns in A: expected (%d, %d), got ' ...
          '(%d, %d).'], n_col, n_col, size(Z, 1), size(Z, 2));
end
% an absolute test: the entries of a projector are at most 1 in absolute
% value, and a relative term of 1e-5 accepted, e.g. Z = 0.999995 for
% tolerance 1e-12
if any(abs(Z(:) - reshape(Z.', [], 1)) > tol) || ...
        any(reshape(abs(Z * Z - Z), [], 1) > tol)
    error('mclsp:input', ['Matrix Z must be symmetric, idempotent and ' ...
          'match the number of columns in A: Z is (%d, %d) but not ' ...
          'symmetric and idempotent (within tolerance).'], n_col, n_col);
end
% (x_lb), (x_ub) Bounds on x and, if signed, on the S-block slacks
[model.x_lb, model.x_ub] = bounds_(model.bounds, n_x);
S_idx = model.S_idx;
lb_z = -Inf(n_col, 1); ub_z = Inf(n_col, 1);
lb_z(1:n_x) = model.x_lb; ub_z(1:n_x) = model.x_ub;
if model.slack_sign && S_idx(2) >= S_idx(1)
    lb_z(S_idx(1):S_idx(2)) = 0;
end
bounded = any(isfinite(lb_z)) || any(isfinite(ub_z));
Z_diag = H('isdiag', Z, tol);
if bounded && ~Z_diag
    error('mclsp:input', 'bounds require a diagonal (0/1) Z.');
end
if bounded && any((diag(Z) < 0.5) & ((lb_z > 0) | (ub_z < 0)))
    error('mclsp:input', ['bounds conflict with Z: a coordinate excluded ' ...
          'by Z (Z_jj = 0) is 0, but its bounds exclude 0.']);
end
if model.scale && ~Z_diag
    error('mclsp:input', 'scale requires a diagonal (0/1) Z.');
end

% (zhat) Bounded least squares on A_k, iterated if r > 1
model.r_max = r;
if size(model.A, 1) > k, r_max = r; else, r_max = 1; end
nrmse_prev = NaN;
for n_iter = 1:r_max
    if n_iter > 1                                      % construct Q and Z
        nrmse_prev = H('nrmse', model.b - model.A * model.zhat, model.b);
        rows = (k + 1):size(model.A, 1);
        Mx = model.A(rows, 1:n_x) * model.zhat(1:n_x);
        e = model.b(rows) - Mx;                        % e_M = b_M - M*x
        e(abs(e) <= model.tolerance * max(norm(model.b), norm(Mx))) = 0;
        Q = diag(-sign(e));
        model.A = [model.A_base(:, 1:S_idx(2)), [zeros(k, size(Q, 2)); Q]];
        Z_delta = size(model.A, 2) - size(model.Z, 1);
        if Z_delta > 0                                 % augment Z by I
            model.Z = blkdiag(model.Z, eye(Z_delta));
            lb_z = [lb_z; -Inf(Z_delta, 1)];
            ub_z = [ub_z;  Inf(Z_delta, 1)];
        end
    end
    % (optional) column scaling D = diag(d), u = D^-1 * z
    AZ = model.A * model.Z;
    if model.scale
        d = sqrt(sum(AZ.^2, 1)).';
        d(d <= 0) = 1;
        d = 1 ./ d;
    else
        d = ones(size(model.A, 2), 1);
    end
    lb_u = lb_z ./ d; ub_u = ub_z ./ d;
    % A_k: A*Z*D with the singular values below the cutoff set to zero
    AZd = AZ .* d.';
    if isempty(AZd)
        U = zeros(size(AZd, 1), 0); sv = zeros(0, 1);
        V = zeros(size(AZd, 2), 0);
    else
        [U, Sg, V] = svd(AZd, 'econ');
        sv = diag(Sg);
    end
    if islogical(model.rcond) && ~model.rcond
        cut = sqrt(max(size(model.A)) * eps);
    elseif islogical(model.rcond)
        cut = model.tolerance;
    else
        cut = model.rcond;
    end
    keep = sv > cut * max([sv; 0]);
    U_k = U(:, keep); V_k = V(:, keep);
    s_k = reshape(sv(keep), [], 1);                    % 0 x 1 if rank 0
    if all(keep), A_k = AZd; else, A_k = (U_k .* s_k.') * V_k.'; end
    model.rank = sum(keep);
    model.sv_discarded = sv(~keep);
    u0 = H('in_Z', model.Z, V_k * ((U_k.' * model.b) ./ s_k));
    model.zhat0 = d .* u0;
    % the bound tolerance tolerance*max|b| / max|A*Z| in units of z
    a_max = max([abs(AZ(:)); 0]);
    if a_max <= 0, a_max = 1; end
    % no floor of 1: a table in units of 1e-9 is fitted as in units of 1
    s_z = max([abs(model.b); 0]) / a_max;
    if ~(isfinite(s_z) && s_z > 0), s_z = 1; end
    if bounded
        [u_hat, fixed, fixed_at, s_step1, e_step1] = bvls_(A_k, model.b, ...
            lb_u, ub_u, diag(model.Z) > 0.5, model.tolerance, ...
            model.iteration_limit, U_k, model.tolerance * s_z ./ d);
    else
        u_hat = u0;
        fixed = false(size(model.A, 2), 1);
        fixed_at = zeros(size(model.A, 2), 1);
        s_step1 = 'converged';
        e_step1 = max([abs(A_k.' * (A_k * u_hat - model.b)); 0]);
    end
    model.zhat = min(max(H('in_Z', model.Z, d .* u_hat), lb_z), ub_z);
    model.nrmse = H('nrmse', model.b - model.A * model.zhat, model.b);
    model.r = n_iter;
    if n_iter > 1 && (model.nrmse == nrmse_prev || ...
            abs(model.nrmse - nrmse_prev) < model.tolerance || ...
            n_iter > model.iteration_limit)
        break;
    end
end
model.fixed = fixed;
model.fixed_at = fixed_at;
if ~all(isfinite(model.zhat))
    model.zhat = NaN(size(model.A, 2), 1);
    error('mclsp:input', 'Pseudoinverse estimate zhat failed.');
end

% (z) Final solution (if available), or set model.z = model.zhat
if ~isempty(o.final), model.final = logical(o.final); end
if isempty(o.alpha), model.alpha = 1; else, model.alpha = double(o.alpha); end
a = model.alpha;
w = [];
st = struct('step1', s_step1, 'rho', 'skipped', 'final', 'skipped', ...
            'solver', '', 'retry', '', 'polish', [], 'tol_v', NaN, ...
            'kkt_error', e_step1, 'bound_error', NaN, 'eq_error', NaN, ...
            'scale', model.scale);
if model.final
    % the solvers: quadprog (alpha > 0), linprog (Lasso); the default
    % quadprog at alpha = 1 is retried with the exact dual Newton method
    user = ~isempty(o.solver);
    if user
        s_cvx = upper(o.solver);
    elseif a == 0
        s_cvx = 'LINPROG';
    else
        s_cvx = 'QUADPROG';
    end
    if strcmp(s_cvx, 'LINPROG') && a ~= 0
        error('mclsp:input', 'solver ''linprog'' requires alpha = 0.');
    end
    if strcmp(s_cvx, 'DUAL NEWTON') && a ~= 1
        error('mclsp:input', 'solver ''dual newton'' requires alpha = 1.');
    end
    if ~user && a == 1, s_all = {'QUADPROG', 'DUAL NEWTON'};
    else, s_all = {s_cvx}; end
    w = A_k * u_hat;                                   % A_k*u0 if unbounded
    if bounded, st.rho = 'bvls'; else, st.rho = 'pinv'; end
    model.rho = norm(model.b - w);
    n_b = norm(model.b);
    f_eq = max(n_b, norm(abs(A_k) * abs(u_hat)));      % scale of the terms
    if f_eq > 0, f_b = min(max(1, n_b), f_eq); else, f_b = max(1, n_b); end
    s_u = max([abs(u_hat); 0]);                        % scale of u
    if ~(s_u > 0 && isfinite(s_u)), s_u = max([abs(u0); 0]); end
    if ~(s_u > 0 && isfinite(s_u)), s_u = 1; end
    f_val = @(u) (1 - a) * sum(abs(u - u0)) + a * sum((u - u0).^2);
    f_hat = f_val(min(max(u_hat, lb_u), ub_u));        % zhat is feasible
    f_tol = sqrt(model.tolerance) * max(f_hat, model.tolerance * (s_u + s_u^2));
    tol_v = sqrt(model.tolerance) * s_u;               % bounds (units of u)
    tol_a = model.tolerance * s_u;
    tol_ve = sqrt(model.tolerance) * f_b;              % ||A_k*z - w*|| (b)
    tol_ae = model.tolerance * f_b;
    st.tol_v = tol_v;
    s_k = sv(keep);                                    % the error in units
    if isempty(s_k)                                    % of u: a small sv
        e_sol = @(u) 0;                                % hides a large error
    else
        e_sol = @(u) norm((U_k.' * (A_k * u - w)) ./ s_k);
    end
    % anchor: a feasible u0 has an objective of 0, i.e. is optimal
    u_c = min(max(u0, lb_u), ub_u);
    e_b = max([lb_u - u0; u0 - ub_u; 0]);
    e_w = max(norm(A_k * u0 - w), norm(A_k * u_c - w));
    retry = ''; kept = {}; reason = '';
    if e_w <= tol_ae && e_b <= tol_a && e_sol(u_c) <= tol_a
        kept = {u_c, 'optimal', 'none (anchor feasible)'};
        s_all = {};
    elseif size(A_k, 1) == 0 || size(A_k, 2) == 0
        % no equality rows or no unknowns: the clipped anchor is exact
        kept = {u_c, 'optimal', 'none (no equality rows)'};
        s_all = {};
    end
    % bounds that no minimizer can reach are not passed to the solver
    r_u = Inf;
    if a < 1, r_u = min(r_u, f_hat / (1 - a)); end
    if a > 0, r_u = min(r_u, sqrt(f_hat / a)); end
    r_b = 2 * r_u + tol_v;
    lb_s = lb_u; lb_s(lb_u < u0 - r_b) = -Inf;
    ub_s = ub_u; ub_s(ub_u > u0 + r_b) = Inf;
    % solve and verify, else retry or fall back to zhat
    for n_try = 1:numel(s_all)
        s_try = s_all{n_try};
        s_cvx = s_try;
        [val, p_stat, msg] = step2_solve_(A_k, w, u0, lb_s, ub_s, a, ...
            s_try, f_b, s_u, V_k, u_hat, lb_u, ub_u);
        if ~isempty(msg)
            reason = msg;
        elseif ~any(strcmp(p_stat, {'optimal', 'optimal_inaccurate'})) || ...
                isempty(val) || ~all(isfinite(val))
            reason = ['status ' p_stat];
        else
            e_b = max([lb_u - val; val - ub_u; 0]);
            z_try = H('in_Z', model.Z, min(max(val, lb_u), ub_u));
            e_w = norm(A_k * z_try - w);
            reason = '';
            if ~(e_w <= tol_ve && e_b <= tol_v)
                reason = sprintf(['verification failed: ||A_k*z - w*||_2 ' ...
                    '= %s (tol %s), bound violation = %s, tol_v = %s'], ...
                    H('fmt', e_w), H('fmt', tol_ve), H('fmt', e_b), ...
                    H('fmt', tol_v));
            elseif e_sol(z_try) > tol_v
                reason = sprintf(['verification failed: ||A_k^+*(A_k*z - ' ...
                    'w*)||_2 = %s > tol_v = %s'], H('fmt', e_sol(z_try)), ...
                    H('fmt', tol_v));
            elseif f_val(z_try) > f_hat + f_tol
                reason = sprintf('objective %s exceeds that of zhat, %s', ...
                    H('fmt', f_val(z_try)), H('fmt', f_hat));
            end
            if isempty(reason)
                kept = {z_try, p_stat, s_try};
                if strcmp(p_stat, 'optimal'), break; end
            end
        end
        if n_try < numel(s_all)                        % inaccurate or failed
            if isempty(reason), retry = [s_try ': status ' p_stat];
            else, retry = [s_try ': ' reason]; end
        end
    end
    if ~isempty(kept)                                  % last verified
        z_fin = kept{1}; s_fin = kept{2}; s_cvx = kept{3};
        reason = '';
    end
    polish = false;
    if isempty(reason) && ~isempty(s_all) && a == 1
        [z_fin, polish] = polish_(A_k, U_k, w, u0, z_fin, lb_u, ub_u, ...
                                  tol_a, tol_v, tol_ae, f_tol);
    end
    if isempty(reason)                                 % common final check
        e_b = max([lb_u - z_fin; z_fin - ub_u; 0]);
        e_w = norm(A_k * z_fin - w);
        e_s = e_sol(z_fin);
        if ~(e_w <= tol_ve && e_b <= tol_v && e_s <= tol_v)
            reason = sprintf(['final verification failed: ||A_k*z - ' ...
                'w*||_2 = %s (tol %s), ||A_k^+*(A_k*z - w*)||_2 = %s, ' ...
                'bound violation = %s, tol_v = %s'], H('fmt', e_w), ...
                H('fmt', tol_ve), H('fmt', e_s), H('fmt', e_b), ...
                H('fmt', tol_v));
        end
    end
    if isempty(reason)
        model.z = min(max(H('in_Z', model.Z, d .* z_fin), lb_z), ub_z);
        st.final = s_fin;
        model.nrmse = H('nrmse', model.b - model.A * model.z, model.b);
    else
        warning('mclsp:warn', 'Step 2 failed (%s); falling back to zhat', ...
                reason);
        model.z = model.zhat;
        st.final = ['fallback: ' reason];
    end
    st.solver = s_cvx;
    st.retry = retry;
    st.polish = polish;
    st.eq_error = norm(A_k * (model.z ./ d) - w);
else
    model.z = model.zhat;
    model.rho = NaN;
end
model.residual = norm(model.b - model.A * model.z);
st.bound_error = max([lb_z - model.z; model.z - ub_z; 0]);
model.status = st;

% (x), (y) Variable and slack components of z
model.x = H('rowmajor', model.z(1:n_x), m, p);
model.y = model.z(n_x + 1:end);

% (kappaC), (kappaB), (kappaA) Condition numbers
C_canon = model.A(1:k, :);
model.kappaC = H('cond', C_canon, o.cond_tolerance);
model.kappaB = H('cond', model.A * H('pinv', C_canon), o.cond_tolerance);
model.kappaA = H('cond', model.A, o.cond_tolerance);

% (r2_partial), (nrmse_partial) M-block-based statistics
model.r2_partial = NaN;
model.nrmse_partial = NaN;
if size(model.A, 1) > k
    rows = (k + 1):size(model.A, 1);
    b_M = model.b(rows);
    res = b_M - model.A(rows, 1:n_x) * model.z(1:n_x);
    model.r2_partial = H('r2', res, b_M);
    model.nrmse_partial = H('nrmse', res, b_M);
end

% (z_lower), (z_upper) Condition-weighted sensitivity band
n_b = norm(model.b);
if n_b > 0 && isfinite(model.kappaA)
    dz = abs(model.z) * ...
         (model.kappaA * norm(model.b - model.A * model.z) / n_b);
else
    dz = Inf(size(model.z));                           % b = 0: unbounded
end
model.z_lower = model.z - dz;
model.z_upper = model.z + dz;
model.x_lower = H('rowmajor', model.z_lower(1:n_x), m, p);
model.x_upper = H('rowmajor', model.z_upper(1:n_x), m, p);
model.y_lower = model.z_lower(n_x + 1:end);
model.y_upper = model.z_upper(n_x + 1:end);
end

function [lb, ub] = bounds_(bounds, n_x)
% bounds as n_x x 1 vectors: empty, a 1 x 2 [lo hi] or an n_x x 2 matrix
% (-Inf/Inf: an unbounded side; NaN is an error)
msg = sprintf(['bounds must be empty, a [lo hi] pair, or an %d x 2 (or ' ...
               '1 x 2) matrix of [lo hi] pairs with lo <= hi.'], n_x);
if isempty(bounds)
    lb = -Inf(n_x, 1); ub = Inf(n_x, 1);
    return;
end
if ~(isnumeric(bounds) && isreal(bounds) && size(bounds, 2) == 2 && ...
        (size(bounds, 1) == 1 || size(bounds, 1) == n_x)) || ...
        any(isnan(bounds(:))) || any(bounds(:, 1) > bounds(:, 2))
    error('mclsp:input', '%s', msg);
end
lb = full(double(bounds(:, 1))) .* ones(n_x, 1);
ub = full(double(bounds(:, 2))) .* ones(n_x, 1);
end

function [z, fixed, fixed_at, status, e_z] = bvls_(A, b, lb, ub, free, ...
                                                   tolerance, limit, U, tol_b)
% min ||b - A*z|| s.t. lb <= z <= ub (bounded-variable least squares,
% Lawson-Hanson / Stark-Parker), verified by the KKT conditions; if the
% active set does not converge, the bounded least-squares problem is solved
% by lsqlin (the counterpart of scipy's BVLS in pyclsp), else the last
% feasible estimate is kept with a warning
n = size(A, 2);
var = free & (lb < ub);                                % movable components
F = var & (isinf(lb) | isinf(ub) | ((lb < 0) & (ub > 0)));
z = free .* min(max(zeros(n, 1), lb), ub);
fixed_at = double(free & ~F);
for j = 1:n                                            % feasible start
    if var(j) && ~F(j)
        if abs(lb(j)) <= abs(ub(j)), z(j) = lb(j); else, z(j) = ub(j); end
    end
end
if any(b ~= 0)
    s_g = norm(A, 'fro') * norm(b);
else
    s_g = norm(A, 'fro')^2;
end
tol_g = tolerance * min(max(1, max([abs(A.' * b); 0])), s_g);
c_n = sqrt(sum(A.^2, 1)).';
mx = max([c_n; realmin]);
c_w = (c_n > 0) .* (c_n / mx) + (c_n <= 0);
visited = {};
reason = 'iteration_limit';
broke = false;
k_rel = [];
for n_pass = 1:max(1, limit)
    while any(F)                                       % least-squares step
        zs = z;
        iF = find(F); iN = find(~F);
        if isempty(iN), rhs = b; else, rhs = b - A(:, iN) * z(iN); end
        zs(iF) = helpers_('pinv', U.' * A(:, iF)) * (U.' * rhs);
        lo = F & (zs < lb - tol_b);
        hi = F & (zs > ub + tol_b);
        if ~any(lo | hi)
            z(iF) = min(max(zs(iF), lb(iF)), ub(iF));
            break;
        end
        t = Inf(n, 1);
        t(lo) = (lb(lo) - z(lo)) ./ (zs(lo) - z(lo));
        t(hi) = (ub(hi) - z(hi)) ./ (zs(hi) - z(hi));
        t_min = max(0, min(t));
        hit = t <= t_min + tolerance;                  % blocking bounds
        z(iF) = min(max(z(iF) + t_min * (zs(iF) - z(iF)), lb(iF)), ub(iF));
        z(hit & lo) = lb(hit & lo);
        z(hit & hi) = ub(hit & hi);
        F(hit) = false;
        fixed_at(hit) = n_pass;
    end
    g = (A.' * (A * z - b)) ./ c_w;                    % KKT conditions
    kkt = -Inf(n, 1);
    at_lb = var & ~F & (z == lb);
    at_ub = var & ~F & (z == ub) & ~at_lb;
    kkt(at_lb) = -g(at_lb) - tol_g;
    kkt(at_ub) =  g(at_ub) - tol_g;
    if ~any(kkt > 0)
        e_z = kkt_error_(z, g, lb, ub, var);           % full KKT check
        if e_z <= tol_g
            fixed = free & ~F;
            status = 'converged';
            return;
        end
        reason = sprintf('KKT error %s > tol_g = %s', ...
                         helpers_('fmt', e_z), helpers_('fmt', tol_g));
        broke = true;
        break;
    end
    [~, k_rel] = max(kkt);
    F(k_rel) = true;
    fixed_at(k_rel) = 0;
    key = [sprintf('%d', F), ',', sprintf('%.17g,', z .* ~F)];
    if any(strcmp(visited, key))
        reason = 'cycle';
        F(k_rel) = false;                              % last feasible point
        fixed_at(k_rel) = n_pass;
        broke = true;
        break;
    end
    visited{end + 1} = key;                            %#ok<AGROW>
end
if ~broke && ~isempty(k_rel)
    F(k_rel) = false;
    fixed_at(k_rel) = n_pass;
end
g = (A.' * (A * z - b)) ./ c_w;
e_z = kkt_error_(z, g, lb, ub, var);
% lsqlin bounded least squares on the movable components
try
    iv = find(var); in = find(~var);
    if isempty(in), rhs = b; else, rhs = b - A(:, in) * z(in); end
    [xf, active] = bvls_fallback_(A(:, iv), rhs, lb(iv), ub(iv), ...
                                  tolerance, U, tol_b(iv) / tolerance);
    z_s = z;
    z_s(iv) = min(max(xf, lb(iv)), ub(iv));
    e_s = kkt_error_(z_s, (A.' * (A * z_s - b)) ./ c_w, lb, ub, var);
    if e_s > tol_g
        error('mclsp:internal', 'KKT error %s > tol_g = %s', ...
              helpers_('fmt', e_s), helpers_('fmt', tol_g));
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
fixed = free & ~F;
status = ['not converged: ' reason];
end

function [x, active] = bvls_fallback_(A, b, lb, ub, tolerance, U, s_x)
% bounded least squares by lsqlin, snapped to the bounds and re-solved on
% the free set; solved in v = x / s_x with the rows divided by f_r, so that
% the absolute tolerances (1e-12) apply to an order-1 problem
if ~toolbox_('lsqlin')
    error('mclsp:internal', 'lsqlin (Optimization Toolbox) is not available');
end
n = size(A, 2);
s_x(~isfinite(s_x) | s_x <= 0) = 1;
if n > 0 && all(abs(s_x - s_x(1)) <= 1e-12 * s_x(1)) && s_x(1) >= 1
    s_x = ones(n, 1);
end
As = A .* s_x.';
f_r = max(norm(b), norm(As, 'fro'));
if ~isfinite(f_r) || f_r <= 0 || (f_r >= 1 && all(s_x == 1)), f_r = 1; end
opts = optimoptions('lsqlin', 'Display', 'off', 'Algorithm', ...
                    'interior-point', 'OptimalityTolerance', 1e-12, ...
                    'ConstraintTolerance', 1e-12, 'MaxIterations', 500);
[v, ~, ~, flag] = lsqlin(As / f_r, b / f_r, [], [], [], [], lb ./ s_x, ...
                         ub ./ s_x, [], opts);
if flag <= 0
    error('mclsp:internal', 'lsqlin exit flag %d', flag);
end
x = min(max(s_x .* v, lb), ub);
tol_x = tolerance * max(s_x, max([abs(x(isfinite(x))); 0]));
at_lb = isfinite(lb) & (x - lb <= tol_x);
at_ub = isfinite(ub) & (ub - x <= tol_x) & ~at_lb;
x(at_lb) = lb(at_lb); x(at_ub) = ub(at_ub);
F = ~(at_lb | at_ub);
if any(F)                                              % exact free part
    x_r = x;
    rhs = b;
    if any(~F), rhs = b - A(:, ~F) * x(~F); end
    x_r(F) = helpers_('pinv', U.' * A(:, F)) * (U.' * rhs);
    if all(isfinite(x_r)) && all(x_r(F) >= lb(F) - tol_x(F)) && ...
            all(x_r(F) <= ub(F) + tol_x(F))
        x = min(max(x_r, lb), ub);
    end
end
active = zeros(n, 1);
active(isfinite(lb) & x == lb) = -1;
active(isfinite(ub) & x == ub & active == 0) = 1;
end

function [val, st, msg] = step2_solve_(A, w, u0, lb, ub, a, solver, f_b, ...
                                       s_u, V_k, u_hat, lb_u, ub_u)
% min f(u - u0) s.t. A*u = w, lb <= u <= ub in v = u / s_u (of order 1),
% with the rows divided by f_b; |d| <= t linearizes the l1 norm
val = []; st = ''; msg = '';
if strcmp(solver, 'DUAL NEWTON')                       % exact (alpha = 1)
    [u, ok, r] = step2_(V_k.', V_k.' * u_hat, u0, lb_u, ub_u, s_u, u_hat);
    if ok, val = u; st = 'optimal'; else, msg = r; end
    return;
end
if ~toolbox_(lower(solver))
    msg = sprintf(['SolverError: %s (Optimization Toolbox) is not ' ...
                   'available; use clspl2'], lower(solver));
    return;
end
n = size(A, 2);
c = u0 / s_u;
Aeq = A * (s_u / f_b);
beq = w / f_b;
lbv = lb / s_u; ubv = ub / s_u;
try
    if a == 1                                          % Ridge: ||v - c||^2
        opts = optimoptions('quadprog', 'Display', 'off', 'Algorithm', ...
            'interior-point-convex', 'OptimalityTolerance', 1e-10, ...
            'ConstraintTolerance', 1e-10, 'MaxIterations', 1000);
        [v, ~, flag] = quadprog(2 * eye(n), -2 * c, [], [], Aeq, beq, ...
                                lbv, ubv, [], opts);
    else                                               % [v; t], t >= |v - c|
        Ain = [eye(n), -eye(n); -eye(n), -eye(n)];
        bin = [c; -c];
        Aeq2 = [Aeq, zeros(size(Aeq, 1), n)];
        lb2 = [lbv; zeros(n, 1)]; ub2 = [ubv; Inf(n, 1)];
        if strcmp(solver, 'LINPROG') || a == 0         % Lasso: sum(t)
            if strcmp(solver, 'LINPROG')
                opts = optimoptions('linprog', 'Display', 'off');
                [vt, ~, flag] = linprog([zeros(n, 1); ones(n, 1)], Ain, ...
                                        bin, Aeq2, beq, lb2, ub2, opts);
            else
                opts = optimoptions('quadprog', 'Display', 'off', ...
                    'Algorithm', 'interior-point-convex', ...
                    'OptimalityTolerance', 1e-10, ...
                    'ConstraintTolerance', 1e-10, 'MaxIterations', 1000);
                [vt, ~, flag] = quadprog(zeros(2 * n), ...
                    [zeros(n, 1); ones(n, 1)], Ain, bin, Aeq2, beq, ...
                    lb2, ub2, [], opts);
            end
        else                                           % Elastic Net / s_u
            Hm = blkdiag(2 * a * s_u * eye(n), zeros(n));
            fv = [-2 * a * s_u * c; (1 - a) * ones(n, 1)];
            opts = optimoptions('quadprog', 'Display', 'off', 'Algorithm', ...
                'interior-point-convex', 'OptimalityTolerance', 1e-10, ...
                'ConstraintTolerance', 1e-10, 'MaxIterations', 1000);
            [vt, ~, flag] = quadprog(Hm, fv, Ain, bin, Aeq2, beq, lb2, ...
                                     ub2, [], opts);
        end
        if isempty(vt), v = []; else, v = vt(1:n); end
    end
catch err
    msg = ['SolverError: ' regexprep(err.message, '\s+', ' ')];
    return;
end
switch flag
    case 1,  st = 'optimal';
    case 2,  st = 'optimal_inaccurate';
    case 0,  st = 'user_limit';
    case -2, st = 'infeasible';
    case -3, st = 'unbounded';
    otherwise, st = sprintf('solver_error (exit flag %d)', flag);
end
if ~isempty(v), val = s_u * v; end
end

function [u, polished] = polish_(A, U, w, u0, u, lb, ub, tolerance, ...
                                 tol_set, tol_eq, tol_f)
% polish a Step 2 solution u (alpha = 1): fix the components within
% tol_set (then tolerance) of a finite bound and project u0 onto A*u = w
% on the free set; keep the result if its bound violation, ||A*u - w||_2
% and the KKT sign violation are <= tolerance and its objective exceeds
% that of u by at most tol_f
u_s = u;
f_max = sum((u_s - u0).^2) + tol_f;                    % not worse than u
B = U.' * A;                                           % A in the U_k basis
polished = false;
for tol_s = [tol_set, tolerance]
    at_lb = isfinite(lb) & (u_s - lb <= tol_s);
    at_ub = isfinite(ub) & (ub - u_s <= tol_s) & ~at_lb;
    F = ~(at_lb | at_ub);                              % free set
    Iset = ~F & (lb < ub);                             % sign conditions
    u_p = u_s; u_p(at_lb) = lb(at_lb); u_p(at_ub) = ub(at_ub);
    B_F = B(:, F);
    if isempty(B_F)
        U_F = zeros(size(B, 1), 0); P_inv = zeros(0, size(B, 1));
    else
        [Ub, Sb, Vb] = svd(B_F, 'econ');
        sb = diag(Sb);
        k_F = sb > max(size(B_F)) * eps * max([sb; 0]);
        U_F = Ub(:, k_F);
        P_inv = (Vb(:, k_F) ./ reshape(sb(k_F), 1, [])) * U_F.';
    end
    r = w;
    if any(~F), r = w - A(:, ~F) * col_(u_p(~F)); end
    u_p(F) = col_(u0(F)) + P_inv * (U.' * r - B_F * col_(u0(F)));
    u_c = min(max(u_p, lb), ub);                       % verify the clipped
    if max([lb - u_p; u_p - ub; 0]) > tolerance || ...
            norm(A * u_c - w) > tol_eq || sum((u_c - u0).^2) > f_max
        continue;
    end
    % bound multipliers mu = h - G*t >= 0 (t: free equality multipliers)
    y = P_inv.' * col_(u_p(F) - u0(F));
    N = null_space_(U_F.');                            % B_F'*N = 0
    s = -ones(numel(u_s), 1); s(at_lb) = 1; s = col_(s(Iset));
    h = s .* (col_(u_p(Iset) - u0(Iset)) - B(:, Iset).' * y);
    G = s .* (B(:, Iset).' * N);
    t_lp = zeros(size(N, 2), 1);
    if ~isempty(h) && size(N, 2) > 0 && min(h) < -tolerance
        t_lp = polish_lp_(G, h, t_lp);
    end
    if max([G * t_lp - h; 0]) <= tolerance
        u = u_c;
        polished = true;
        return;
    end
end
end

function v = col_(v)
% v as a column (a scalar indexed by a false mask is 0 x 0, not 0 x 1)
v = reshape(v, [], 1);
end

function t = polish_lp_(G, h, t0)
% min max(-mu): min s subject to G*t - s <= h, s >= 0 (linprog)
t = t0;
if ~toolbox_('linprog'), return; end
m = size(G, 2);
try
    opts = optimoptions('linprog', 'Display', 'off');
    [x, ~, flag] = linprog([zeros(m, 1); 1], [G, -ones(size(G, 1), 1)], ...
                           h, [], [], [-Inf(m, 1); 0], Inf(m + 1, 1), opts);
    if flag == 1, t = x(1:m); end
catch
end
end

function ok = toolbox_(f)
% the solver f of the Optimization Toolbox with its optimoptions (GNU
% Octave's optim package has quadprog/lsqlin/linprog, but other signatures
% and no optimoptions)
ok = exist(f, 'file') == 2 && exist('optimoptions') ~= 0;  %#ok<EXIST>
end

function N = null_space_(X)
% orthonormal basis of the null space (scipy.linalg.null_space)
n = size(X, 2);
if size(X, 1) == 0 || n == 0
    N = eye(n);
    return;
end
[~, ~, V] = svd(X);
s = svd(X);                                            % (diag of a 1 x n S
num = sum(s > max(s) * max(size(X)) * eps);            % is a matrix)
N = V(:, num + 1:n);
end

function e = kkt_error_(z, g, lb, ub, var)
v = abs(g);
v(z <= lb) = -g(z <= lb);
v(z >= ub & ~(z <= lb)) = g(z >= ub & ~(z <= lb));
v(~var) = 0;
e = max([v; 0]);
end

function [u, ok, reason] = step2_(B, c, u0, lb, ub, s_u, u_r)
% min ||u - u0||^2 s.t. B*u = c, lb <= u <= ub (B with orthonormal rows; u_r,
% here u_hat, a feasible point with B*u_r = c),
% solved exactly by a semismooth Newton method on the dual: u(lambda) =
% clip(u0 - B'*lambda), the gradient F(lambda) = B*u(lambda) - c. The
% direction is the regularized Newton step (B_F*B_F' + mu*I) \ F on the free
% set, mu = min(1, ||F||/s_0) with s_0 = max(s_u, ||u0||_inf) (a singular
% B_F*B_F', e.g. a solution on the bounds, still gives a direction; near the
% solution, mu -> 0 and it is the Newton step), and the step is its exact
% maximizer along the direction (the dual is piecewise quadratic: a flat
% segment is crossed to its breakpoint), safeguarded by an Armijo
% backtracking and a gradient step (a step that leaves lambda unchanged is
% rejected). If lambda stalls (when |u|, |u0| >> its own accuracy, rounding
% can lose the digits of u), the program is solved in the primal on the face
% of lambda, anchored at u_r: u_F = u_r,F + B_F^+ r + N*N'*(u0_F - u_r,F),
% r = c - B*[u_A; u_r,F], N a basis of null(B_F), kept if ||F|| shrinks.
% Converged at ||F|| <= 1e-12*s_u; an exit at ||F|| <= 1e-6*s_u is left to
% the verification of the caller. (If |u0| exceeds |u| by ~1/eps, binary64
% cannot separate the feasible points by ||u - u0||^2 nor sign their KKT
% multipliers: the face solve is then optimal on its face only.)
ok = true; reason = '';
if ~all(isfinite([u0(:); c(:); u_r(:); B(:)])) || any(isnan([lb(:); ub(:)]))
    u = u_r; ok = false;
    reason = 'non-finite input (u0, c, u_r or B)';
    return;
end
lam = zeros(size(B, 1), 1);
tolF = 1e-12 * s_u;
s_0 = max([s_u; abs(u0)]);
if size(B, 1) == 0                                     % A_k = 0: clip(u0)
    u = min(max(u0, lb), ub);
    return;
end
for it = 1:1000
    v = u0 - B.' * lam;
    u = min(max(v, lb), ub);
    F = B * u - c;
    nF = norm(F);
    if nF <= tolF, return; end
    g0 = 0.5 * (u - u0).' * (u - u0) + lam.' * F;
    iF = find((v > lb) & (v < ub));                    % free coordinates
    acc = false;
    for newton = [1, 0]
        if newton
            mu = min(1, nF / s_0);                     % regularization
            if isempty(iF)
                d = F;
            else
                BF = B(:, iF);
                Hm = BF * BF.';
                Hm = (Hm + Hm.') / 2;
                [X, L] = eig(Hm);
                L = max(diag(L), 0);
                d = (X ./ (L + mu).') * (X.' * F);
            end
        else
            d = F;                                     % gradient ascent
        end
        slope = F.' * d;
        t = exact_step_(v, B.' * d, lb, ub, slope);    % else a unit step
        if ~(t > 0 && isfinite(t)), t = 1; end
        t_min = 1e-10 * min(1, t);
        while t >= t_min
            lam1 = lam + t * d;
            if isequal(lam1, lam), break; end          % below its rounding
            u1 = min(max(u0 - B.' * lam1, lb), ub);
            F1 = B * u1 - c;
            nF1 = norm(F1);
            g1 = 0.5 * (u1 - u0).' * (u1 - u0) + lam1.' * F1;
            % Armijo ascent, or (a rounding guard) a smaller ||F|| with g
            % lower by no more than its rounding level
            if isfinite(g1) && (g1 >= g0 + 1e-4 * min(t, 1) * slope || ...
                    (g1 >= g0 - 1e-13 * max(1, abs(g0)) && nF1 < nF))
                acc = true;
                break;
            end
            t = t / 2;
        end
        if acc, break; end
        if ~newton, break; end
    end
    if ~acc, break; end
    lam = lam1;
end
v = u0 - B.' * lam;
u = min(max(v, lb), ub);
F = B * u - c;
fr = v >= lb & v <= ub & lb < ub;                     % free (closed)
if norm(F) > tolF && any(fr)                           % primal, on the face
    BF = B(:, fr);
    r = c - BF * u_r(fr);
    if ~all(fr), r = r - B(:, ~fr) * u(~fr); end
    s = svd(BF);
    [~, ~, V] = svd(BF);
    N = V(:, sum(s > max(size(BF)) * eps * max([s; 0])) + 1:end);
    u1 = u;
    u1(fr) = u_r(fr) + helpers_('pinv', BF) * r + N * (N.' * (u0(fr) - u_r(fr)));
    u1 = min(max(u1, lb), ub);
    F1 = B * u1 - c;
    if norm(F1) < norm(F), u = u1; F = F1; end
end
if norm(F) <= 1e-6 * s_u, return; end                  % verified by caller
ok = false;
reason = sprintf('dual Newton did not converge (||B*u - c||_2 = %s)', ...
                 helpers_('fmt', norm(B * u - c)));
end

function t = exact_step_(v, w, lb, ub, p)
% maximizer t > 0 of the concave phi(t) = g(lambda + t*d), phi'(0) = p > 0:
% with z(t) = v - t*w (w = B'*d), phi'(t) = p + w'*(clip(z(t)) - clip(v))
% is continuous, nonincreasing and linear between the breakpoints (z_i at
% a finite lb_i < ub_i; a fixed lb_i = ub_i has none). A bisection over the
% sorted breakpoints, with phi' evaluated exactly, finds the piece of the
% root, on which phi'' = -sum(w_i^2) over the i free there is computed
% exactly and the linear equation solved; t <= t_cap (beyond it, the
% breakpoints are dropped) and a numerically empty piece is stepped over
% (Inf: none found)
t = Inf;
if ~(p > 0 && isfinite(p)), return; end
mw = max(abs(w));
if ~(mw > 0), return; end
t_cap = min(1e300 / mw, realmax);                      % |t*w| <= 1e300
u_c = min(max(v, lb), ub);
mv = w ~= 0 & lb < ub;                                 % movable
il = mv & isfinite(lb); iu = mv & isfinite(ub);
T = [(v(il) - lb(il)) ./ w(il); (v(iu) - ub(iu)) ./ w(iu)];
T = unique(T(T > 0 & T <= t_cap & isfinite(T)));       % sorted, ties merged
lo = 0; hi = numel(T) + 1;                             % phi'(T(lo)) > 0
while hi - lo > 1                                      % phi'(T(hi)) <= 0
    j = floor((lo + hi) / 2);
    if p + w.' * (min(max(v - T(j) * w, lb), ub) - u_c) > 0
        lo = j;
    else
        hi = j;
    end
end
t0 = 0; p0 = p;
if lo > 0
    t0 = T(lo);
    p0 = p + w.' * (min(max(v - t0 * w, lb), ub) - u_c);
end
last = hi > numel(T);                                  % the last piece
if ~last
    t1 = T(hi); tm = (t0 + t1) / 2;
else
    t1 = t_cap; tm = min(t0 + max(1, t0), t_cap);
end
if ~(tm > t0 && tm < t1)                               % numerically empty
    if ~last, t = t1; end
    return;
end
z = v - tm * w;
k = sum(w(z > lb & z < ub) .^ 2);                      % -phi'' on the piece
if k > 0
    t = min(t0 + p0 / k, t1);
elseif ~last
    t = t1;
end
end
