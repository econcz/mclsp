function model = solve_core_(model, o, sub, cut)
% SOLVE_CORE_ The two steps of CLSP (documented in clsp.m); `o` is the
% struct of options. If r = 1 (or there are no M rows) and Z is diagonal,
% the connected blocks of A*Z (its rows and columns joined by its exact
% nonzeros) are solved apart, Step 1 and Step 2 each at its own scales,
% when the scales of two blocks (the largest term |b_i| + (|A|*|c|)_i of
% their rows, c the point of the bounds nearest 0) differ by more than 1e6;
% otherwise the model is solved whole. The cutoff rcond*sigma_max is that
% of the whole A*Z (rank adds up), so that the split changes the
% computation, not the estimator. `sub` (the solve of one block of a split
% model: no split, no diagnostics of the whole model) and `cut` (the
% absolute singular-value cutoff of the whole model) are set by
% solve_blocks_ only.
if nargin < 3, sub = false; end
if nargin < 4, cut = []; end
H = @helpers_;
% (rmsa), (nrmse_ttest), (cv_alpha_result) Reset previous diagnostics
for f = {'rmsa', 'rmsa_i', 'rmsa_dkappaC', 'rmsa_dkappaB', 'rmsa_dkappaA', ...
         'rmsa_dnrmse', 'rmsa_dzhat', 'rmsa_dz', 'rmsa_dx', 'nrmse_ttest', ...
         'cv_alpha_result'}
    model.(f{1}) = [];
end
model.rmsa_failures = 0;
model.nrmse_ttest_failures = 0;

% (controls) Scalar options, validated before any use
flags = {'final', 'slack_sign', 'scale', 'zero_diagonal'};
for k = 1:numel(flags)
    v = o.(flags{k});
    if ~(isempty(v) || (isscalar(v) && (islogical(v) || ...
            (isnumeric(v) && isreal(v) && (v == 0 || v == 1)))))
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
if isa(o.solver, 'string') && isscalar(o.solver) && ~ismissing(o.solver)
    o.solver = char(o.solver);
end
if ~((isnumeric(o.solver) && isempty(o.solver)) || ...
        (ischar(o.solver) && (isempty(o.solver) || isrow(o.solver))))
    error('mclsp:input', 'solver must be [] or a single solver name.');
end
if ~isempty(o.cond_tolerance) && ~(isnumeric(o.cond_tolerance) && ...
        isscalar(o.cond_tolerance) && isreal(o.cond_tolerance) && ...
        isfinite(o.cond_tolerance) && ...
        o.cond_tolerance >= 0 && o.cond_tolerance < 1)
    error('mclsp:input', ['cond_tolerance must be empty or a finite ' ...
          'number in [0, 1).']);
end
% kept for the diagnostic refits ([]: the internal cutoff of 1e-14)
model.cond_tolerance = double(o.cond_tolerance);
% the solver of the fit (upper-cased; an empty struct if none was given),
% reused by the refits of clsp_corr, clsp_ttest and clsp_cv_alpha
if isempty(o.solver)
    model.solver_args = struct();
else
    model.solver_args = struct('solver', upper(o.solver));
end

% (A), (b) Construct a conformable canonical form for the CLSP estimator
zd = ~isempty(o.zero_diagonal) && logical(o.zero_diagonal);
if ~isempty(o.C) || ~isempty(o.M) || (~isempty(o.m) && ~isempty(o.p)) || ...
        (isnumeric(o.C) && size(o.C, 2) > 0) || ...
        (isnumeric(o.M) && size(o.M, 2) > 0)
    model = canonize_(model, o.problem, o.C, o.S, o.M, o.b, o.m, o.p, ...
                      o.i, o.j, zd);
elseif isempty(model.A_base)
    error('mclsp:input', 'At least one of C, M, m or p must be provided.');
elseif ~isempty(o.b)                                   % stored A, new b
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

% (zhat) Settings of the first step, validated before the bounds
r = o.r;
if ~(isnumeric(r) && isscalar(r) && isreal(r) && isfinite(r) && r >= 1 && ...
        r == round(r))
    error('mclsp:input', 'Number of refinement iterations r must be >= 1.');
end
r = min(double(r), 2^31 - 1);                          % until convergence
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
            isfinite(v) && v >= 0 && v < 1)))
        error('mclsp:input', ['rcond must be empty, true, false or a ' ...
              'finite number in [0, 1).']);
    end
    if islogical(v), model.rcond = v; else, model.rcond = double(v); end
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
    model.iteration_limit = min(double(v), 2^31 - 1);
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
% an absolute test, since the entries of a projector are at most 1 in
% absolute value (a relative term of 1e-5 accepted e.g. Z = 0.999995 for
% tolerance 1e-12)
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
if ~isempty(o.final), model.final = logical(o.final); end
if isempty(o.alpha), model.alpha = 1; else, model.alpha = double(o.alpha); end
% (blocks) the connected blocks of A*Z (its exact nonzeros), if their
% scales differ by more than 1e6, are solved apart, Step 1 and Step 2 each
% at the scales of its own rows and unknowns (r = 1, a diagonal Z; see
% blocks_): in one solve, the rounding of a block of 1e15 reached the rows
% of a block of 1
if ~sub && r_max == 1
    blk = blocks_(model.A, model.Z, model.b, lb_z, ub_z);
else
    blk = {};
end
if ~isempty(blk)
    % one cutoff for every block, rcond*sigma_max of the whole A*Z*D (of
    % its rows that are not exactly zero): the split changes the
    % computation, not the estimator
    AZ  = model.A * model.Z;
    A_w = AZ .* d_col_(AZ, model.scale).';
    A_w = A_w(any(A_w ~= 0, 2), :);
    try
        cut = rtol_(model, A_w) * max([svd(A_w); 0]);
    catch
        error('mclsp:input', ['Pseudoinverse estimate zhat failed: SVD ' ...
              'did not converge.']);
    end
    model = solve_blocks_(model, blk, lb_z, ub_z, o.solver, cut);
    model = finish_(model, m, p, o.cond_tolerance);
    return;
end
nrmse_prev = NaN;
for n_iter = 1:r_max
    % NRMSE of the previous iteration; Q = diag(-sign(e_M)), Z augmented
    if n_iter > 1
        nrmse_prev = H('nrmse', model.b - model.A * model.zhat, model.b);
        rows  = (k + 1):size(model.A, 1);
        M_x   = model.A(rows, 1:n_x);
        x_hat = model.zhat(1:n_x);
        b_M   = model.b(rows);
        e     = b_M - M_x * x_hat;                     % e_M = b_M - M*x
        % rounding noise, relative to the terms of each row of b_M - M*x
        e(abs(e) <= model.tolerance * (abs(b_M) + abs(M_x) * abs(x_hat))) = 0;
        Q = diag(-sign(e));
        model.A = [model.A_base(:, 1:S_idx(2)), [zeros(k, size(Q, 2)); Q]];
        Z_delta = size(model.A, 2) - size(model.Z, 1);
        if Z_delta > 0                                 % augment Z by I
            model.Z = blkdiag(model.Z, eye(Z_delta));
            lb_z = [lb_z; -Inf(Z_delta, 1)];           %#ok<AGROW>
            ub_z = [ub_z;  Inf(Z_delta, 1)];           %#ok<AGROW>
        end
    end
    % (optional) column scaling D = diag(d), u = D^-1*z (range-safe column
    % lengths)
    AZ   = model.A * model.Z;
    d    = d_col_(AZ, model.scale);
    lb_u = lb_z ./ d;                                  % bounds on u
    ub_u = ub_z ./ d;
    % the exact zero rows of A*Z*D are left out of A_k (r_in: the rows
    % kept): one with b_i = 0 changes nothing, one with b_i ~= 0 only adds
    % b_i^2 to rho^2 (and residual^2), and either made the rows of A_k
    % dependent
    A_d  = AZ .* d.';
    r_in = any(A_d ~= 0, 2);
    A_r  = A_d(r_in, :);
    b_r  = model.b(r_in);
    % A_k: A*Z*D with the singular values below the cutoff set to zero
    try
        [U, sv, V] = H('svd', A_r);
    catch
        error('mclsp:input', ['Pseudoinverse estimate zhat failed: SVD ' ...
              'did not converge.']);
    end
    % the cutoff rcond*sigma_max, the default rcond counting the rows
    % kept, or that of the whole model (a block, see solve_blocks_)
    if isempty(cut)
        keep = sv > rtol_(model, A_r) * max([sv; 0]);
    else
        keep = sv > cut;
    end
    U_k = U(:, keep); V_k = V(:, keep);
    s_k = reshape(sv(keep), [], 1);                    % (0 x 1 if rank 0)
    if all(keep), A_k = A_r; else, A_k = (U_k .* s_k.') * V_k.'; end
    model.rank = sum(keep);
    % (with the zero singular values of the zero rows, min(size(A)) in all)
    model.sv_discarded = [sv(~keep); zeros(min(size(A_d)) - numel(sv), 1)];
    % the minimum-norm least-squares estimate, refined once in the rows of
    % A_k (refine_): an SVD mixes them; the correction lies in the row
    % space, so that u0 stays minimum-norm
    u0 = H('in_Z', model.Z, refine_(A_k, b_r, ...
                                    @(rv) V_k * ((U_k.' * rv) ./ s_k)));
    model.zhat0 = d .* u0;
    % bounded least squares on A_k (BVLS), with the bound tolerance of each
    % component in the scale of its own rows (see bvls_); s_z = max|b| /
    % max|A*Z| (1 if b = 0), converted to u (divided by d), is only the
    % scale of the columns of the lsqlin fallback
    a_max = max([abs(AZ(:)); 0]);
    if a_max <= 0, a_max = 1; end
    s_z = max([abs(model.b); 0]) / a_max;
    if ~(isfinite(s_z) && s_z > 0), s_z = 1; end
    if bounded
        noise = [];                                    % a truncated A_k
        if ~all(keep), noise = (abs(U_k) .* s_k.') * abs(V_k.'); end
        [u_hat, fixed, fixed_at, s_step1, e_step1] = bvls_(A_k, b_r, ...
            lb_u, ub_u, diag(model.Z) > 0.5, model.tolerance, ...
            model.iteration_limit, U_k, noise, s_z ./ d);
    else
        u_hat    = u0;
        fixed    = false(size(model.A, 2), 1);
        fixed_at = zeros(size(model.A, 2), 1);
        s_step1  = 'converged';
        e_step1  = max([abs(A_k.' * (A_k * u_hat - b_r)); 0]);
    end
    model.zhat  = to_z_(model, d, u_hat, lb_z, ub_z);
    model.nrmse = H('nrmse', model.b - model.A * model.zhat, model.b);
    % stop on convergence (NRMSE = Inf in both iterations if sd(b) = 0)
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
% (range) a connected block whose rows differ in scale by more than 1e12:
% its small rows are met only to the rounding of its large ones
warn_range_(A_r, u_hat, b_r);

% (z) Final solution (if available), or set model.z = model.zhat
st = struct('step1', s_step1, 'rho', 'skipped', 'final', 'skipped', ...
            'solver', '', 'retry', '', 'polish', [], 'tol_v', NaN, ...
            'kkt_error', e_step1, 'scale', model.scale, ...
            'bound_error', NaN, 'eq_error', NaN);
w = [];
if model.final
    a = model.alpha;
    % no equality rows or no unknowns: no solver is called
    no_eq = size(A_k, 1) == 0 || size(A_k, 2) == 0;
    % scale s_u of the unknowns u for the Step 2 tolerances: ||u_hat||_inf
    % of the bounded Step 1 fit (else ||u0||_inf, else 1); not the bounds
    % (a loose bound says nothing about the solution) and not u0 first
    % (huge along a small singular value)
    s_u = 1;
    for v = [max([abs(u_hat); 0]), max([abs(u0); 0])]
        if isfinite(v) && v > 0, s_u = v; break; end
    end
    f_val = @(u) (1 - a) * sum(abs(u - u0)) + a * sum((u - u0).^2);
    % zhat is feasible for the program, so z must not be worse
    f_hat = f_val(min(max(u_hat, lb_u), ub_u));
    f_tol = sqrt(tol) * max(f_hat, tol * (s_u + s_u^2));
    % the correction y = (u - u_hat) / s_d from the bounded Step 1 fit
    % u_hat, which meets every row (A_k*u_hat = w*): the rows become
    % A_k*y = 0, so the solver's error scales with the size s_d =
    % ||u_hat - u0||_inf (<= s_u) of the correction, not with the largest
    % unknown or row
    s_d = 1;
    for v = [min(max([abs(u_hat - u0); 0]), s_u), s_u]
        if isfinite(v) && v > 0, s_d = v; break; end
    end
    % the solvers: quadprog (alpha > 0) or linprog (alpha = 0) by default;
    % the default quadprog at alpha = 1 is retried with the exact dual
    % Newton method, the default linprog with quadprog, and quadprog
    % otherwise with the tolerances 1e-8 of CLARABEL (the counterpart of
    % the retry of CLARABEL in rclsp and pyclsp): at 1e-10, its interior
    % point did not converge on badly scaled bound rows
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
    s_all = {s_cvx, false};
    if ~user && a == 1
        s_all(2, :) = {'DUAL NEWTON', false};
    elseif ~user && a == 0
        s_all(2, :) = {'QUADPROG', false};
    elseif strcmp(s_cvx, 'QUADPROG')
        s_all(2, :) = {'QUADPROG', true};
    end
    % bounds that no minimizer can reach are not passed to the solver:
    % f(u) <= f(zhat) gives |u_j - u0_j| <= r_u, and a loose bound far
    % outside u0 +- r_u (e.g. 1e12) degrades the solver's accuracy; the
    % verification below checks all bounds
    r_u = Inf;
    if a < 1, r_u = min(r_u, f_hat / (1 - a)); end
    if a > 0, r_u = min(r_u, sqrt(f_hat / a)); end
    r_b  = 2 * r_u + sqrt(tol) * s_u;                  % with a margin
    i_lb = find(isfinite(lb_u) & (lb_u >= u0 - r_b));
    i_ub = find(isfinite(ub_u) & (ub_u <= u0 + r_b));
    % in units of y, each bound multiplied by s_d / v_j, v_j = the size
    % |u_hat_j| of its variable (at least tolerance*s_u, at most s_d), as
    % the rows
    v_b  = min(max(abs(u_hat), tol * s_u), s_d);
    % (bounded) least-squares fitted vector (w) and its residual (rho),
    % also of the zero rows left out of A_k (b_i, with w*_i = 0)
    w = A_k * u_hat;                                   % A_k*u0 if unbounded
    if bounded, st.rho = 'bvls'; else, st.rho = 'pinv'; end
    model.rho = H('norm2', [b_r - w; model.b(~r_in)]);
    % every tolerance of a row or an unknown below is componentwise: in the
    % row's own terms or the unknown's own size, with a floor equal to the
    % rounding error of the quantity computed; t_row, the terms of each row
    % at u_hat, and sig_j, the size of each unknown in its largest row,
    % (|A_k|*|u_hat| + |w*|)_i / |a_ij| over the coefficients above
    % sqrt(eps) of the largest of their column (0 in no row)
    ep    = eps;
    eps_r = 30 * ep;
    n_r   = size(A_k, 1);
    n_u   = size(A_k, 2);
    A_abs = abs(A_k);
    a_nz  = A_abs > max(size(A_k)) * ep * max([A_abs(:); 0]);
    a_sg  = A_abs > sqrt(ep) * H('cmax0', A_abs).';
    t_row = A_abs * abs(u_hat) + abs(w);
    A_sg  = A_abs; A_sg(~a_sg) = 1;
    Rs    = t_row ./ A_sg; Rs(~a_sg) = 0;
    sig   = H('cmax0', Rs);
    % absolute floor of each row (fl_row): the rounding of its unknowns,
    % 10*eps*(|A_k|*sig)_i, and the noise of a truncated A_k (singular
    % values discarded), 30*eps*(|U_k|*S_k*|V_k|'*|u|)_i
    U_a   = abs(U_k);
    V_a   = abs(V_k);
    rnd   = 10 * ep * (A_abs * sig);
    if all(keep)
        fl_row = @(u) rnd;
    else
        fl_row = @(u) rnd + eps_r * (U_a * (s_k .* (V_a.' * abs(u))));
    end
    % A_k*u = w* (residual = rho) as A_k*y = 0, each row divided by its own
    % terms at u_hat, at least tolerance*(|A_k|*sig)_i: a row of 1 is held
    % as tightly as one of 1e8
    r_d   = max(t_row, tol * (A_abs * sig));
    % but by at most s_d*(its largest coefficient above the rounding
    % noise): a row whose terms far exceed the correction keeps
    % coefficients of order 1; a row whose terms and unknowns are all 0 at
    % u_hat, by that bound
    A_nz  = A_abs; A_nz(~a_nz) = 0;
    a_row = H('rmax0', A_nz);
    c_r   = a_row > 0;
    r_d(c_r) = min(r_d(c_r), s_d * a_row(c_r));
    z_r   = ~(r_d > 0);
    r_d(z_r & c_r) = s_d * a_row(z_r & c_r);
    r_d(z_r & ~c_r) = 1;
    % (the entries of A_k at its rounding noise, n*eps*max|A_k| or below,
    % are 0 for the solvers: multiplied by s_d/r_d of a row whose terms are
    % 0 at u_hat, e.g. a zero total of cells at 0, they became coefficients
    % of 1e-9 that the simplex and interior-point methods of MATLAB met
    % exactly, which cut the optimum off)
    A_y   = A_nz .* sign(A_k) .* (s_d ./ r_d);         % rows of A_k*y = 0
    % (dependent rows, rank(A_k) < its rows, are passed as an independent
    % subset of the scaled rows, chosen by a QR factorization with column
    % pivoting of A_y': the presolve of quadprog declared the rows of a
    % rank-deficient table with scales of 1e6 inconsistent, although y = 0
    % meets them; the right-hand side is 0, so the subset has the same
    % solutions, and every row is verified below)
    if size(U_k, 2) < n_r && n_u > 0
        [~, ~, e_q] = qr(A_y.', 0);
        A_y = A_y(sort(e_q(1:size(U_k, 2))), :);
    end
    % the normwise checks, which can only reject a point: tol_v of the
    % error in the units of u, ||A_k^+*(A_k*u - w*)||_2, reported in
    % status.tol_v; tol_a, the same for the anchor
    tol_v = sqrt(tol) * s_u;
    tol_a = tol * s_u;
    if isempty(s_k)
        e_sol = @(u) 0;
    else
        e_sol = @(u) H('norm2', (U_k.' * (A_k * u - w)) ./ s_k);
    end
    % largest ratio of a row's error to its tolerance (<= 1: every row
    % met), |A_k*u - w*|_i <= c*(|A_k|*|u| + |w*|)_i + fl_row_i
    r_row = @(u, c) max([abs(A_k * u - w) ./ ...
                         max(c * (A_abs * abs(u) + abs(w)) + fl_row(u), ...
                             realmin); 0]);
    % variables held at a bound by their row: if w*_i is, within f_lh, the
    % smallest (largest) value of row i over the bounds (e.g. a zero total
    % of cells >= 0), each variable of the row lies at the bound that
    % attains it in every feasible point, so a solver value within its
    % tolerance (t_v) of that bound is set there (i_fix, v_fix);
    % coefficients below sqrt(eps) of the row's largest count as 0
    i_fix = zeros(0, 1); v_fix = zeros(0, 1);
    if n_r > 0 && n_u > 0
        a_big = A_abs > sqrt(ep) * H('rmax0', A_abs);
        L_u   = repmat(lb_u.', n_r, 1);                % bounds by column
        U_u   = repmat(ub_u.', n_r, 1);
        v_lo  = U_u; v_lo(A_k > 0) = L_u(A_k > 0);     % attains the minimum
        v_hi  = L_u; v_hi(A_k > 0) = U_u(A_k > 0);     % the maximum
        T_lo  = A_k .* v_lo; T_lo(~a_big) = 0;
        T_hi  = A_k .* v_hi; T_hi(~a_big) = 0;
        r_lo  = sum(T_lo, 2);
        r_hi  = sum(T_hi, 2);
        % f_lh: the rounding of the row's own terms, plus its part of w* on
        % the coefficients that count as 0, plus its floor fl_row
        T_sm  = A_abs .* abs(u_hat).'; T_sm(a_big) = 0;
        f_lh  = eps_r * t_row + fl_row(u_hat) + sum(T_sm, 2);
        f_lo  = isfinite(r_lo) & (w - r_lo <= f_lh);
        f_hi  = isfinite(r_hi) & (r_hi - w <= f_lh) & ~f_lo;
        v_all = NaN(n_r, n_u);
        c_hi  = a_big & repmat(f_hi, 1, n_u);
        c_lo  = a_big & repmat(f_lo, 1, n_u);
        v_all(c_hi) = v_hi(c_hi);
        v_all(c_lo) = v_lo(c_lo);
        v_min = cfmin_(v_all);
        v_max = -cfmin_(-v_all);
        i_fix = find(isfinite(v_min) & (v_min == v_max));
        v_fix = v_min(i_fix);                          % (one bound each)
    end
    % the clipped anchor and its distance to the bounds, within the
    % tolerance of its own size plus the rounding of u0 = A_k^+*b,
    % 30*eps*(|V_k|*S_k^-1*|U_k|'*|b|)_j
    u_c  = min(max(u0, lb_u), ub_u);
    d_a  = max(max(lb_u - u0, u0 - ub_u), 0);
    a_in = all(d_a <= tol * abs(u0) + ...
                      eps_r * (V_a * ((U_a.' * abs(b_r)) ./ s_k)));
    retry  = '';
    kept   = {};                                       % verified solution
    reason = '';
    s_fin  = '';
    z_fin  = u_hat;
    % the exact polish (a diagonal Z): every row in its own terms, with the
    % floor fl_row
    z_diag = isdiag(model.Z);
    % the anchor, without a solver: every row within tolerance + 30*eps of
    % its own terms (plus fl_row)
    if a_in && e_sol(u_c) <= tol_a && r_row(u_c, tol + eps_r) <= 1
        kept  = {u_c, 'optimal', 'none (anchor feasible)', false};
        s_all = cell(0, 2);
    elseif no_eq
        % no rows or no columns: the objective is separable, and the
        % clipped anchor is the exact minimizer
        kept  = {u_c, 'optimal', 'none (no equality rows)', false};
        s_all = cell(0, 2);
    end
    d_0 = (u_hat - u0) / s_d;
    % solve, verify and polish, else retry or fall back to zhat
    for n_try = 1:size(s_all, 1)
        s_try  = s_all{n_try, 1};
        s_cvx  = s_try;
        polish = false;
        % the solver resolves u_j to its accuracy times v_b_j, so the
        % tolerance of each unknown's bounds (and of its snap to a held
        % bound and of the active set of the alpha = 1 polish) is
        % sqrt(tolerance) times its own size, at least v_b_j
        s_tr = max(abs(u_hat), v_b);
        t_v  = sqrt(tol) * s_tr;
        [val, p_stat, msg] = step2_solve_(A_y, d_0, u_hat, s_d, lb_u, ...
            ub_u, i_lb, i_ub, v_b, a, s_try, s_all{n_try, 2}, V_k, u0, s_u);
        reason = '';
        if ~isempty(msg)
            reason = msg;
        elseif ~any(strcmp(p_stat, {'optimal', 'optimal_inaccurate'})) || ...
                isempty(val) || ~all(isfinite(val))
            reason = ['status ' p_stat];
        else
            z_fin = val;
            hold_ = abs(z_fin(i_fix) - v_fix) <= t_v(i_fix);
            z_fin(i_fix(hold_)) = v_fix(hold_);
            % largest ratio of a bound's crossing to its tolerance
            e_b = max([max(max(lb_u - z_fin, z_fin - ub_u), 0) ./ t_v; 0]);
            % in the subspace of Z: an excluded u_j is free in A_k*u = w*
            z_fin = H('in_Z', model.Z, min(max(z_fin, lb_u), ub_u));
            if e_b > 1
                reason = sprintf(['verification failed: a bound is ' ...
                                  'crossed by %.3e times its tolerance'], e_b);
            end
            e_s = e_sol(z_fin);                        % in units of u
            if isempty(reason) && e_s > tol_v
                reason = sprintf(['verification failed: ||A_k^+*(A_k*z ' ...
                                  '- w*)||_2 = %.3e > tol_v = %.3e'], ...
                                 e_s, tol_v);
            end
            f_fin = f_val(z_fin);                      % not worse than zhat
            if isempty(reason) && f_fin > f_hat + f_tol
                reason = sprintf(['objective %.6g exceeds that of ' ...
                                  'zhat, %.6g'], f_fin, f_hat);
            end
        end
        if isempty(reason) && a == 1
            % not worse than z_fin; every row within its own terms (with
            % the floor fl_row); the tolerances of each unknown in its own
            % size (s_tr), ||A_k*u - w*||_2 not checked (tol_eq = Inf)
            [z_fin, polish] = polish_(A_k, U_k, w, u0, z_fin, lb_u, ub_u, ...
                                      tol * s_tr, t_v, Inf, f_tol, tol, ...
                                      fl_row);
        end
        if isempty(reason) && z_diag
            % the solver meets the KKT conditions only relative to its
            % largest terms; the exact polish is kept if every row is met
            % in its own terms, it passes the checks above and it is not
            % worse than z_fin, else z_fin is kept
            z_p = polish_en_(A_k, w, z_fin, u0, lb_u, ub_u, a, fl_row);
            if ~isempty(z_p)
                z_p = H('in_Z', model.Z, min(max(z_p, lb_u), ub_u));
                if row_ratio_(A_k, w, z_p, fl_row) <= 1 && ...
                        e_sol(z_p) <= tol_v && ...
                        f_val(z_p) <= f_val(z_fin) + f_tol
                    z_fin  = z_p;
                    polish = true;
                end
            end
        end
        % every row (of the polished point for alpha <= 1), else the retry
        if isempty(reason)
            r_f = r_row(z_fin, sqrt(tol));
            if r_f > 1
                reason = sprintf(['verification failed: a row of A_k*z = ' ...
                                  'w* is unmet by %.3e times its ' ...
                                  'tolerance'], r_f);
            end
        end
        if isempty(reason)
            kept = {z_fin, p_stat, s_try, polish};
            if strcmp(p_stat, 'optimal'), break; end
        end
        if n_try < size(s_all, 1)                      % inaccurate or failed
            if isempty(reason), r_msg = ['status ' p_stat];
            else, r_msg = reason; end
            if isempty(retry), retry = [s_try ': ' r_msg];
            else, retry = [retry '; ' s_try ': ' r_msg]; end %#ok<AGROW>
        end
    end
    polish = false;                                    % (no verified try)
    if ~isempty(kept)                                  % last verified
        [z_fin, s_fin, s_cvx, polish] = kept{:};
        reason = '';
    end
    if isempty(reason)                                 % common final check
        % (z_fin lies within its bounds: it was clipped)
        e_s = e_sol(z_fin);
        r_f = r_row(z_fin, sqrt(tol));
        if e_s > tol_v
            reason = sprintf(['final verification failed: ||A_k^+*(A_k*z ' ...
                              '- w*)||_2 = %.3e > tol_v = %.3e'], e_s, tol_v);
        elseif r_f > 1
            % every row, also a small one next to large ones, within
            % sqrt(tolerance) of its terms, plus its floor fl_row (zhat
            % meets them all: w* = A_k*zhat)
            reason = sprintf(['final verification failed: a row of ' ...
                              'A_k*z = w* is unmet by %.3e times its ' ...
                              'tolerance'], r_f);
        end
    end
    if isempty(reason)
        model.z = to_z_(model, d, z_fin, lb_z, ub_z);
        model.nrmse = H('nrmse', model.b - model.A * model.z, model.b);
        st.final = s_fin;
    else
        warning('mclsp:warn', 'Step 2 failed (%s); falling back to zhat', ...
                reason);
        model.z = model.zhat;
        st.final = ['fallback: ' reason];
    end
    st.solver = s_cvx;
    st.retry  = retry;
    st.polish = polish;
    st.tol_v  = tol_v;
else
    model.z = model.zhat;
    model.rho = NaN;
end
model.residual = H('norm2', model.b - model.A * model.z);
st.bound_error = max([lb_z - model.z; model.z - ub_z; 0]);
if model.final
    st.eq_error = H('norm2', A_k * (model.z ./ d) - w);
end
model.status = st;
if sub, return; end                                    % (a block)
model = finish_(model, m, p, o.cond_tolerance);
end

function c = rtol_(model, A)
% the relative singular-value cutoff of A_k: rcond = false (the default)
% sqrt(max(size(A))*eps) of the rows kept, true: tolerance, else rcond
if islogical(model.rcond) && ~model.rcond
    c = sqrt(max([size(A), 0]) * eps);
elseif islogical(model.rcond)
    c = model.tolerance;
else
    c = model.rcond;
end
end

function d = d_col_(AZ, scale)
% the column scaling d = 1 / ||(A*Z)_j||_2 (1 for zero columns; range-safe
% lengths), or ones without scaling
if scale
    c = helpers_('col_norms', AZ);
    d = ones(size(AZ, 2), 1);
    d(c > 0) = 1 ./ c(c > 0);
else
    d = ones(size(AZ, 2), 1);
end
end

function z = to_z_(model, d, u, lb_z, ub_z)
% z = D*u in the subspace of Z, clipped to the bounds
z = min(max(helpers_('in_Z', model.Z, d .* u), lb_z), ub_z);
end

function v = cfmin_(X)
% smallest entry of each column of X other than NaN (Inf for a column of
% NaN only or of no rows)
if size(X, 1) == 0
    v = Inf(size(X, 2), 1);
    return;
end
v = min(X, [], 1).';                                   % (NaN omitted)
v(isnan(v)) = Inf;
end

function [lb, ub] = bounds_(bounds, n_x)
% bounds as n_x x 1 vectors: empty, a 1 x 2 [lo hi] or an n_x x 2 matrix
% (-Inf/Inf: an unbounded side; NaN, lo = Inf or hi = -Inf is an error)
msg = sprintf(['bounds must be empty, a [lo hi] pair or an %d x 2 (or ' ...
               '1 x 2) matrix of [lo hi] pairs with lo <= hi.'], n_x);
if isempty(bounds)
    lb = -Inf(n_x, 1); ub = Inf(n_x, 1);
    return;
end
if isnumeric(bounds) && ~isreal(bounds)
    error('mclsp:input', 'bounds must be real, not complex.');
end
if ~(isnumeric(bounds) && ismatrix(bounds) && size(bounds, 2) == 2 && ...
        (size(bounds, 1) == 1 || size(bounds, 1) == n_x)) || ...
        any(isnan(bounds(:))) || any(bounds(:, 1) > bounds(:, 2)) || ...
        any(bounds(:, 1) == Inf) || any(bounds(:, 2) == -Inf)
    error('mclsp:input', '%s', msg);
end
lb = full(double(bounds(:, 1))) .* ones(n_x, 1);
ub = full(double(bounds(:, 2))) .* ones(n_x, 1);
end

function [k, lab_r, lab_c] = components_(A)
% connected components of the bipartite graph of the exact nonzeros of A
% (row i and column j joined if A_ij ~= 0); a zero row or a zero column is
% a component of its own, numbered in the order of their first row, then
% of their first column (as scipy's connected_components)
[m, n] = size(A);
nz = A ~= 0;
lab_r = zeros(m, 1);
lab_c = zeros(n, 1);
k = 0;
for q = 1:m                                            % breadth first
    if lab_r(q) ~= 0, continue; end
    k = k + 1;
    lab_r(q) = k;
    f_r = q;
    while ~isempty(f_r)
        f_c = find(any(nz(f_r, :), 1) & (lab_c == 0).');
        lab_c(f_c) = k;
        f_r = find(any(nz(:, f_c), 2) & (lab_r == 0));
        lab_r(f_r) = k;
    end
end
i_c = find(lab_c == 0);                                % zero columns
lab_c(i_c) = k + (1:numel(i_c));
k = k + numel(i_c);
end

function blk = blocks_(A, Z, b, lb, ub)
% the connected blocks of A*Z to be solved apart, or {}. The blocks are the
% connected components of the exact nonzeros of A*Z (no threshold) that
% have rows and columns; its zero rows and zero columns belong to no block.
% The scale of a block is the largest term of its rows, |b_i| + (|A|*|c|)_i,
% c = clip(0, lb, ub) (the smallest feasible size of each unknown). The
% model is split if the scales of two blocks differ by more than 1e6 (a
% block of scale 0 next to any other); otherwise, as for one block or a
% non-diagonal Z, it is solved whole ({}). Returns an n_blocks x 2 cell
% array of the rows and the columns of each block
blk = {};
if isempty(A) || ~isdiag(Z), return; end
A_z  = A .* (diag(Z) > 0.5).';                         % (a 0/1 mask)
[~, lab_r, lab_c] = components_(A_z);
r_nz = any(A_z ~= 0, 2);
c_nz = any(A_z ~= 0, 1).';
ids  = unique(lab_r(r_nz));
if numel(ids) < 2, return; end
t = abs(b) + abs(A_z) * abs(min(max(0, lb), ub));
sc = zeros(numel(ids), 1);
for q = 1:numel(ids), sc(q) = max([t(r_nz & lab_r == ids(q)); 0]); end
if max(sc) <= 1e6 * max(min(sc), realmin), return; end
blk = cell(numel(ids), 2);
for q = 1:numel(ids)
    blk{q, 1} = find(r_nz & lab_r == ids(q));
    blk{q, 2} = find(c_nz & lab_c == ids(q));
end
end

function model = solve_blocks_(model, blk, lb_z, ub_z, solver, cut)
% Solve the blocks of a split model apart and assemble it. Each block is
% solved as a model of its own (solve_core_ with its rows, columns, bounds
% and the diagonal of Z, r = 1, the settings and the solver of the model):
% Step 1 and Step 2, with all their tolerances, at the scales of its own
% rows and unknowns, and with the absolute singular-value cutoff `cut` of
% the whole model. An unknown in no row takes its anchor 0 clipped to its
% bounds (the exact minimizer, also of the whole model); a zero row adds
% b_i^2 to rho^2 and residual^2. zhat0, zhat, z, fixed and fixed_at are
% assembled; rank adds up; the discarded singular values are joined
% (padded with zeros to min(m, n) - rank values); rho = sqrt(sum rho_k^2 +
% sum b_i^2) over the zero rows; the statuses are combined: the first step1
% status that is not 'converged', the first fallback (else
% 'optimal_inaccurate' if one is, else 'optimal'), the solvers that ran
% (else the first label 'none (...)'), the retries joined, polish if every
% block that ran a solver was polished, and the largest tol_v and
% kkt_error; residual, bound_error and eq_error are of the whole model
A = model.A;
b = model.b;
[m, n] = size(A);
free = diag(model.Z) > 0.5;
bounded = any(isfinite(lb_z)) || any(isfinite(ub_z));
% unknowns in no row: the anchor 0 clipped to the bounds; fixed as by Step
% 1 of the whole model (at a bound that excludes 0 or lb = ub, or both
% bounds finite on one side of 0)
z_0 = min(max(0, lb_z), ub_z); z_0(~free) = 0;
in_F = free & (lb_z < ub_z) & ...
       (isinf(lb_z) | isinf(ub_z) | ((lb_z < 0) & (ub_z > 0)));
fixed = bounded & free & (~in_F | (z_0 ~= 0));
fixed_at = double(fixed);
zhat0 = zeros(n, 1);
zhat = z_0;
z = zhat;
r_out = true(m, 1);                                    % zero rows
rnk = 0;
svs = zeros(0, 1);
sts = {};
rhos = zeros(0, 1);
spec = model.spec;
spec.m = []; spec.p = [];
for q = 1:size(blk, 1)
    R = blk{q, 1}; J = blk{q, 2};
    s_b = model_();                                    % settings, solver
    s_b.A_base = A(R, J);
    s_b.C_idx = [numel(R), numel(J)];                  % all columns in x
    s_b.S_idx = [numel(J) + 1, numel(J)];
    s_b.spec = spec;
    s_b.bounds = [lb_z(J), ub_z(J)];
    s_b.rcond = model.rcond;
    s_b.tolerance = model.tolerance;
    s_b.iteration_limit = model.iteration_limit;
    s_b.scale = model.scale;
    zj = diag(model.Z);
    o_b = struct('problem', '', 'C', [], 'S', [], 'M', [], 'b', b(R), ...
                 'm', [], 'p', [], 'i', 1, 'j', 1, 'zero_diagonal', false, ...
                 'r', 1, 'Z', diag(zj(J)), 'rcond', [], 'tolerance', [], ...
                 'iteration_limit', [], 'final', model.final, ...
                 'alpha', model.alpha, 'cond_tolerance', [], ...
                 'bounds', [], 'slack_sign', false, 'scale', [], ...
                 'solver', solver);
    if all(isinf(s_b.bounds(:))), s_b.bounds = []; end
    s_b = solve_core_(s_b, o_b, true, cut);
    zhat0(J)    = s_b.zhat0;
    zhat(J)     = s_b.zhat;
    z(J)        = s_b.z;
    fixed(J)    = s_b.fixed;
    fixed_at(J) = s_b.fixed_at;
    rnk         = rnk + s_b.rank;
    r_out(R)    = false;
    svs         = [svs; s_b.sv_discarded(:)];          %#ok<AGROW>
    sts{end + 1} = s_b.status;                         %#ok<AGROW>
    if isnan(s_b.rho), rhos(end + 1, 1) = 0;           %#ok<AGROW>
    else, rhos(end + 1, 1) = s_b.rho; end              %#ok<AGROW>
end
sv = sort(svs, 'descend');
model.zhat0 = zhat0;
model.zhat = zhat;
model.z = z;
model.rank = rnk;
model.sv_discarded = [sv; zeros(max(0, min(m, n) - rnk - numel(sv)), 1)];
model.fixed = fixed;
model.fixed_at = fixed_at;
model.r = 1;
model.nrmse = helpers_('nrmse', b - A * z, b);
S = [sts{:}];
s1 = {S.step1};
q = find(~strcmp(s1, 'converged'), 1);
if isempty(q), step1 = 'converged'; else, step1 = s1{q}; end
st = struct('step1', step1, 'rho', 'skipped', 'final', 'skipped', ...
            'solver', '', 'retry', '', 'polish', [], 'tol_v', NaN, ...
            'kkt_error', max([S.kkt_error]), 'scale', model.scale, ...
            'bound_error', NaN, 'eq_error', NaN);
if model.final
    sol  = {S.solver};
    ran  = ~strncmp(sol, 'none', 4);
    labs = unique(sol(ran), 'stable');
    fins = {S.final};
    q = find(strncmp(fins, 'fallback', 8), 1);
    if ~isempty(q)
        fin = fins{q};
    elseif any(strcmp(fins, 'optimal_inaccurate'))
        fin = 'optimal_inaccurate';
    else
        fin = 'optimal';
    end
    rts = {S.retry};
    rts = rts(~cellfun(@isempty, rts));
    model.rho = helpers_('norm2', [rhos; b(r_out)]);
    if bounded, st.rho = 'bvls'; else, st.rho = 'pinv'; end
    st.final = fin;
    if isempty(labs), st.solver = sol{1};
    else, st.solver = strjoin(labs, ', '); end
    if ~isempty(rts), st.retry = strjoin(rts, '; '); end
    pol = {S(ran).polish};
    st.polish = any(ran) && all(cellfun(@(v) isequal(v, true), pol));
    st.tol_v = max([S.tol_v]);
    st.eq_error = helpers_('norm2', [S.eq_error]);
else
    model.rho = NaN;
end
model.residual = helpers_('norm2', b - A * z);
st.bound_error = max([lb_z - z; z - ub_z; 0]);
model.status = st;
end

function warn_range_(A, u, b)
% Warn if, in a connected block of A (its exact nonzeros), the scales of
% the rows (|A|*|u| + |b|)_i differ by more than 1e12: its small rows are
% then met only to the rounding of its large ones, and their fit may be
% inaccurate. A row counts if b_i ~= 0 or its terms exceed the rounding
% level 30*eps of the block's largest row (a zero total of cells at 0 is no
% small row)
if isempty(A), return; end
[kc, lab] = components_(A);
a_u = abs(A) * abs(u);
b_a = abs(b);
t   = a_u + b_a;
top = zeros(kc, 1);                                    % largest row
for q = 1:numel(t), top(lab(q)) = max(top(lab(q)), t(q)); end
use = (t > 0) & ((b_a > 0) | (a_u > 30 * eps * top(lab)));
if ~any(use), return; end
low = Inf(kc, 1);                                      % smallest row used
for q = find(use).', low(lab(q)) = min(low(lab(q)), t(q)); end
ok = isfinite(low) & low > 0;
rate = max([top(ok) ./ low(ok); 1]);
if rate > 1e12
    warning('mclsp:warn', ['the rows of a connected block of A differ in ' ...
            'scale by a factor of %.1e (> %.0e): its small rows are met ' ...
            'only to the rounding of its large ones, and their fit may be ' ...
            'inaccurate'], rate, 1e12);
end
end

function model = finish_(model, m, p, cond_tolerance)
% Last part of the solve, after Step 1 and Step 2 (of every block of a
% split model): the variable and slack parts of z, the condition numbers of
% A, the statistics of the M rows and the sensitivity band
H = @helpers_;
k = model.C_idx(1); n_x = model.C_idx(2);
% (x), (y) Variable and slack components of z
model.x = H('rowmajor', model.z(1:n_x), m, p);
model.y = model.z(n_x + 1:end);
% (kappaC), (kappaB), (kappaA) Condition numbers of A itself (the cutoff
% cond_tolerance, not rcond)
C_canon = model.A(1:k, :);
model.kappaC = H('cond', C_canon, cond_tolerance);
model.kappaB = H('cond', model.A * H('pinv', C_canon), cond_tolerance);
model.kappaA = H('cond', model.A, cond_tolerance);
% (r2_partial), (nrmse_partial) Statistics of the M block (range-safe)
model.r2_partial = NaN;
model.nrmse_partial = NaN;
if size(model.A, 1) > k
    rows = (k + 1):size(model.A, 1);
    b_M = model.b(rows);
    res = b_M - model.A(rows, 1:n_x) * model.z(1:n_x);
    model.r2_partial = H('r2', res, b_M);
    model.nrmse_partial = H('nrmse', res, b_M);
end
% (z_lower), (z_upper) Condition-weighted sensitivity band (range-safe
% norms)
n_b = H('norm2', model.b);
if n_b > 0
    dz = model.kappaA * H('norm2', model.b - model.A * model.z) / n_b;
else
    dz = Inf;                                          % b = 0: unbounded
end
if isfinite(dz), dz = abs(model.z) * dz; else, dz = Inf(size(model.z)); end
model.z_lower = model.z - dz;
model.z_upper = model.z + dz;
model.x_lower = H('rowmajor', model.z_lower(1:n_x), m, p);
model.x_upper = H('rowmajor', model.z_upper(1:n_x), m, p);
model.y_lower = model.z_lower(n_x + 1:end);
model.y_upper = model.z_upper(n_x + 1:end);
end
% an extra line to even the total number
