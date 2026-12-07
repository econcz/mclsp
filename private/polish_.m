function [u_out, polished] = polish_(A, U, w, u0, u, lb, ub, tolerance, ...
                                     tol_set, tol_eq, tol_f, tol_row, ...
                                     floor_row)
% POLISH_ Polish a Step 2 solution u (alpha = 1) on its active set.
%   The components within tol_set (then sqrt(tol_set.*tolerance), then
%   tolerance) of a finite bound are fixed at it, and u0 is projected onto
%   A*u = w on the free set. The result is kept if its bound violation and
%   the KKT sign violation are <= tolerance, ||A*u - w||_2 <= tol_eq (the
%   solve passes Inf), every row satisfies |A*u - w|_i <=
%   tol_row*(|A|*|u| + |w|)_i + floor_row(u)_i (floor_row a function
%   handle) and its objective ||u - u0||_2^2 exceeds that of u by at most
%   tol_f. A candidate that fails the check of the rows has the components
%   it fixed in its unmet rows (not those with lb = ub, nor those whose
%   entries there are rounding noise, <= n*eps*max|A|, n = max(size(A)))
%   released and is projected again; then the components that cross a
%   bound by more than tolerance are fixed again and those whose
%   multipliers have the wrong sign are released, until an active set
%   repeats (at most 21 sets of each detection). A candidate reached by a
%   release is kept only if it meets the rows and the sign conditions at
%   the rounding level (each row within 10*n*eps of its terms plus
%   floor_row; each multiplier within 100*n*eps of its own terms plus the
%   largest ones, its coefficients at the rounding noise ignored). If none
%   is kept, of the first candidates (of the three thresholds) that failed
%   only the rows, the one with the smallest largest ratio of a row's error
%   to its tolerance is returned, not as polished, if that ratio is smaller
%   than for u. tolerance and tol_set are scalars or one value per
%   component. The sign conditions are checked by a small linear program
%   (linprog; without the Optimization Toolbox, a dense simplex method).
u_s   = u(:); u0 = u0(:); w = w(:);
n     = numel(u_s);
ep    = eps;
f_max = sum((u_s - u0).^2) + tol_f;                    % not worse than u
% relative rounding level of a candidate after a release: of its
% multipliers (e_m) and of its rows (e_c)
e_m   = 100 * max(size(A)) * ep;
e_c   = 10  * max(size(A)) * ep;
A_abs = abs(A);
% entries of A_k at the rounding noise, which do not tie a component to a
% row
a_tiny = max(size(A)) * ep * max([A_abs(:); 0]);
u_min = [];                                            % rows unmet
r_min = Inf;
B     = U.' * A;                                       % A in the U_k basis
tv    = @(x) x(:) .* ones(n, 1);
cl    = @(x) reshape(x, [], 1);                        % (x(false) of a scalar
                                                       % is 0 x 0)
tol_v = tv(tolerance);
% the middle threshold separates e.g. a cell of 0 that SCS left at
% 2*tolerance from a cell of 51 within tol_set (= 108) of the bound 0
thr = {tv(tol_set), sqrt(tv(tol_set) .* tol_v), tol_v};
for q = 1:3
    tol_s = thr{q};
    at_lb = isfinite(lb) & (u_s - lb <= tol_s);
    at_ub = isfinite(ub) & (ub - u_s <= tol_s) & ~at_lb;
    seen  = {};                                        % active sets tried
    while numel(seen) <= min(2 * n, 20)                % <= 21 sets
        key = sprintf('%d', [at_lb; at_ub]);
        if any(strcmp(seen, key)), break; end
        seen{end + 1} = key;                           %#ok<AGROW>
        rel_c = numel(seen) > 1;                       % after a release
        % projection on fs; a near-null direction of B(:, fs) can move u_F
        % far along it, so the objective is checked as well
        fs    = ~(at_lb | at_ub);                      % free set
        Iset  = ~fs & (lb < ub);                       % sign conditions
        u_p   = u_s; u_p(at_lb) = lb(at_lb); u_p(at_ub) = ub(at_ub);
        B_F   = B(:, fs);
        [Us, s, Vs] = helpers_('svd', B_F);            % fs may be empty
        k_F   = s > max(size(B_F)) * ep * max([s; 0]); % cutoff of pinv
        U_F   = Us(:, k_F);
        V_F   = Vs(:, k_F);
        P_inv = (V_F ./ reshape(s(k_F), 1, [])) * U_F.';
        u_F0  = cl(u0(fs));
        u_p(fs) = u_F0 + P_inv * (U.' * (w - A(:, ~fs) * cl(u_p(~fs))) - ...
                                  B_F * u_F0);
        lo    = fs & (u_p < lb - tol_v);               % bound violated
        hi    = fs & (u_p > ub + tol_v) & ~lo;
        if rel_c && any(lo | hi)                       % fixed again
            at_lb = at_lb | lo;
            at_ub = at_ub | hi;
            continue;
        end
        u_c   = min(max(u_p, lb), ub);                 % verify the clipped
        if any(lo | hi) || sum((u_c - u0).^2) > f_max, break; end
        e_ok  = helpers_('norm2', A * u_c - w) <= tol_eq;
        % bound multipliers mu = h - G*t >= 0 (t: free equality
        % multipliers) within tolerance, after a release within the
        % rounding level of their terms |u - u0| + |B|'*|y|
        y     = P_inv.' * (cl(u_p(fs)) - u_F0);       % u_F - u0_F = P'*y
        N     = helpers_('null', U_F.');               % B_F'*N = 0
        sg    = -ones(n, 1); sg(at_lb) = 1; sg = cl(sg(Iset));
        hh    = u_p - u0 - B.' * y;
        h     = sg .* cl(hh(Iset));
        G     = sg .* (B(:, Iset).' * N);
        if rel_c                                       % rounding noise of G
            G(abs(G) <= e_m * (abs(B(:, Iset).') * abs(N))) = 0;
        end
        t_lp  = zeros(size(N, 2), 1);
        dd    = abs(u_p - u0) + abs(B.') * abs(y);
        dd    = cl(dd(Iset));
        if rel_c
            d = e_m * (dd + max([dd; 0]));
        else
            d = cl(tol_v(Iset));
        end
        % min max(-mu / d); a first candidate first unscaled (the tolerances
        % of the LP solver are absolute: either can find a t)
        if rel_c, c_all = {d}; else, c_all = {ones(sum(Iset), 1), d}; end
        for qc = 1:numel(c_all)
            c_d = c_all{qc};
            if ~(any(Iset) && size(N, 2) > 0 && any(h - G * t_lp < -d))
                break;
            end
            t_lp = polish_lp_(G ./ c_d, h ./ c_d, t_lp);
        end
        mu    = h - G * t_lp;
        if ~rel_c && any(mu < -d), break; end          % wrong signs
        % rows within tol_row (first candidate) or the rounding level
        if rel_c, c_r = e_c; else, c_r = tol_row; end
        r_i   = abs(A * u_c - w) ./ max(c_r * (A_abs * abs(u_c) + abs(w)) + ...
                                        floor_row(u_c), realmin);
        r_mx  = max([r_i; 0]);
        if e_ok && r_mx <= 1 && all(mu >= -d)
            u_out = u_c;
            polished = true;
            return;
        end
        if ~rel_c && e_ok && r_mx < r_min
            u_min = u_c;
            r_min = r_mx;
        end
        % a component fixed here, not by lb = ub, that an unmet row needs
        % (e.g. a small cell at 0 next to large ones) is released, after a
        % release also one with a wrong sign
        rel = any(A_abs(r_i > 1, :) > a_tiny, 1).';
        rel(Iset) = rel(Iset) | (mu < -d);
        rel = rel & Iset;
        if ~any(rel), break; end
        at_lb = at_lb & ~rel;
        at_ub = at_ub & ~rel;
    end
end
% no first candidate meets every row: the one closest to them, if it is
% closer than u (a rejected polish can still beat a noisy u), not as
% polished
r_u = abs(A * u_s - w) ./ max(tol_row * (A_abs * abs(u_s) + abs(w)) + ...
                              floor_row(u_s), realmin);
if ~isempty(u_min) && r_min < max([r_u; 0])
    u_out = u_min;
    polished = false;
    return;
end
u_out = u(:);
polished = false;
end

function t = polish_lp_(G, h, t0)
% min max(-mu): min s subject to G*t - s <= h, s >= 0 (linprog, the dual
% simplex method; without the Optimization Toolbox, the dense simplex method
% of lp_simplex_; t0 on failure)
t = t0;
m = size(G, 2);
if ~helpers_('toolbox', 'linprog')
    [x, st] = lp_simplex_([zeros(m, 1); 1], [G, -ones(size(G, 1), 1)], ...
                          h, m);
    if st == 0, t = x(1:m); end
    return;
end
ws = warning('off', 'all');                            % (not passed on)
c_w = onCleanup(@() warning(ws));
try
    opts = lp_opts_();
    [x, ~, flag] = linprog([zeros(m, 1); 1], [G, -ones(size(G, 1), 1)], ...
                           h, [], [], [-Inf(m, 1); 0], Inf(m + 1, 1), opts);
    if flag == 1, t = x(1:m); end
catch
end
end
% an extra line to even the total number
