function [u_out, reason] = polish_en_(A, w, u, u0, lb, ub, alpha, ...
                                     floor_row, it_max)
% POLISH_EN_ Exact Step 2 point for 0 <= alpha <= 1 by a primal active-set
% method from the verified solver point u.
%   Step 2 minimizes f(u) = (1 - alpha)*||u - u0||_1 + alpha*||u - u0||_2^2
%   subject to B*u = w (B = A_k, w = w*) and lb <= u <= ub. With d = u - u0,
%   a multiplier lambda and xi_j in the subdifferential of |d_j|, its KKT
%   conditions read 2*alpha*d_j + (1 - alpha)*xi_j + (B'*lambda)_j = mu_j,
%   mu_j = 0 for a free u_j, mu_j >= 0 at a lower and <= 0 at an upper
%   bound. An interior-point solver meets them relative to its largest
%   terms, so a small u_j next to large ones can be far from its optimum
%   while f is within the solver's tolerance; they are solved here with
%   every tolerance in the terms of its own row, cell or condition.
%
%   Each cell is fixed (on a bound or its kink) or free. On the free set F
%   with the signs s of d_F, the equality problem min alpha*||d_F||_2^2 +
%   (1 - alpha)*s_F'*d_F s.t. B*u = w is solved for the correction of u:
%   its rows by B_F^+ (singular values of B_F below 10*max(size(B))*eps*
%   ||B||_2, the noise of a truncated SVD, dropped), its null-space part
%   from d_F and N*N'*s_F (N: null space of B_F) separately, then two passes
%   of refinement of the rows and of the free conditions. A step that would
%   change a sign or cross a bound stops there and fixes that cell; at a
%   full step, cells that end on (or by noise across) their kink or a bound
%   are fixed there, and then the most violated kink or bound condition is
%   released, one at a time. Rows that the free set cannot meet release one
%   fixed cell in them. For alpha = 0 (a linear program), a minimum-norm
%   step restores the rows, f decreases along -N*N'*s_F until a cell
%   blocks, and a released cell moves by a simplex-like step. A repeated
%   active set switches the release to Bland's rule.
%
%   Every tolerance is componentwise: a row is met within 10*eps*(n_i + 1)
%   of its own terms plus floor_row; a cell is on a bound or its kink
%   within t_j, the rounding level of its own value and anchor plus the
%   largest move that keeps each of its rows within its tolerance; a step
%   below the rounding level of the cell does not block; a KKT condition
%   holds within the rounding level of its own terms and of lambda, plus
%   2*alpha times that of its cell. The linear program that shifts lambda
%   in its null space is solved by linprog (dual simplex; without the
%   Optimization Toolbox, by the dense simplex method of lp_simplex_).
%
%   floor_row: a function handle of u, the absolute floor of each row;
%   it_max: the limit of the iterations (4*n + 20 if omitted). Returns the
%   polished point and '' or [] and the reason ('cycle', 'limit',
%   'overfixed', 'free unmet', 'locked', 'unbounded' or 'rows').
ep    = eps;
B     = A;
B_abs = abs(B);
w  = w(:); u0 = u0(:); u = u(:); lb = lb(:); ub = ub(:);
n  = numel(u);
m  = numel(w);
c1 = 1 - alpha;
a  = alpha;
if nargin < 9 || isempty(it_max), it_max = 4 * n + 20; end
% entries above the rounding noise of a truncated SVD (as in polish_)
a_tiny = max([size(B), 0]) * ep * max([B_abs(:); 0]);
big    = B_abs > a_tiny;
nnz_r  = sum(big, 2);
nnz_c  = sum(big, 1).';
B_inv  = zeros(size(B));
B_inv(big) = 1 ./ B_abs(big);
if isempty(B)
    s_cut = 0;
else
    s_cut = 10 * max(size(B)) * ep * max(svd(B));
end
[t_b0, t_k0] = t_cell(u);
fix   = lb >= ub;
% the nearer bound: a cell at its upper bound 7 (lb = 0) within t_j of
% both was taken at 0, whose sign condition then failed
at_lb = ~fix & isfinite(lb) & (u - lb <= t_b0) & (u - lb <= ub - u);
at_ub = ~fix & isfinite(ub) & (ub - u <= t_b0) & ~at_lb;
kink  = ~(fix | at_lb | at_ub) & (abs(u - u0) <= t_k0);
free  = ~(fix | at_lb | at_ub | kink);
s = sign(u - u0);
u(fix | at_lb) = lb(fix | at_lb);
u(at_ub) = ub(at_ub);
u(kink) = u0(kink);
seen  = {};
bland = false;                                         % anti-cycling rule
need  = false(n, 1);                                   % released for rows
u_out = []; reason = 'limit';
for it = 1:it_max                                      %#ok<FXUP>
    res  = w - B * u;
    rows = all(abs(res) <= e_row(u));                  % rows met at u
    key  = [sprintf('%d', [free; at_lb; at_ub]), ' ', ...
            sprintf('%g,', s(free)), ' ', sprintf('%d', rows)];
    if any(strcmp(seen, key))
        % a degenerate vertex: the smallest violated index is released
        % from now on (Bland)
        if bland, u_out = []; reason = 'cycle'; return; end
        bland = true;
        seen = {};
    end
    seen{end + 1} = key;                               %#ok<AGROW>
    B_F = B(:, free);
    n_F = size(B_F, 2);
    [Us, sv, Vs] = helpers_('svd', B_F);
    % A_k (a truncated SVD) carries noise of eps*||A_k|| in each entry
    k_F = sv > max(max(size(B_F)) * ep * max([sv; 0]), s_cut);
    U_k = Us(:, k_F);
    V_k = Vs(:, k_F);
    P   = (V_k ./ reshape(sv(k_F), 1, [])) * U_k.';    % B_F^+
    P_abs = abs(P);
    V_abs = abs(V_k);
    % terms summed in V_k'*x (nonzeros of each column) and in V_k*y
    n_V = sum(V_k ~= 0, 1).' + size(V_k, 2);
    s_f = s(free);
    d_F = u(free) - u0(free);
    lim = 1;
    % the rows: a minimum-norm step, refined twice (each residual is exact
    % to its own terms, while B_F^+ mixes a row of 9 with rows of 7.6e8)
    p = P * res;
    for q = 1:2
        u_r = u; u_r(free) = u_r(free) + p;
        p = p + P * (w - B * u_r);
    end
    % rows that the free set cannot meet in their own terms (without the
    % null-space part): one cell fixed in them is released
    u_n = u; u_n(free) = u_n(free) + p;
    r_n = w - B * u_n;
    bad = abs(r_n) > e_row(u_n);
    if any(bad)
        % their residual that the free set cannot remove (on the null space
        % of B_F') and the rows that share it
        q_r = r_n - U_k * (U_k.' * r_n);
        inv = bad | (abs(q_r) >= 1e-3 * max(abs(q_r(bad))));
        % the cell whose move reduces it most and is allowed: a kink in
        % either direction, a bound only inwards
        g_r = B(inv, :).' * q_r(inv);
        ok  = (sum(big(inv, :), 1).' > 0) & ...
              (kink | (at_lb & (g_r > 0)) | (at_ub & (g_r < 0)));
        if ~any(ok), u_out = []; reason = 'overfixed'; return; end
        sc = abs(g_r); sc(~ok) = -1;
        [~, j] = max(sc);
        if kink(j)
            s(j) = sign(g_r(j));
            kink(j) = false;
        elseif at_lb(j)
            s(j) = sign(lb(j) - u0(j)); if s(j) == 0, s(j) = 1; end
            at_lb(j) = false;
        else
            s(j) = sign(ub(j) - u0(j)); if s(j) == 0, s(j) = -1; end
            at_ub(j) = false;
        end
        free(j) = true;
        need(j) = true;
        continue;
    end
    if a > 0
        % the null-space part: from d_F, and from s_F times its weight;
        % then two passes of refinement of the rows and of the free
        % conditions (by their residual after the fit of lambda)
        p = p - (d_F - V_k * (V_k.' * d_F)) - c1 / (2 * a) * nul(s_f, 0);
        if n_F > 0, n_ref = 2; else, n_ref = 0; end
        for q = 1:n_ref
            u_r = u; u_r(free) = u_r(free) + p;
            d_r = u_r(free) - u0(free);
            g   = 2 * a * d_r + c1 * s_f;
            lam = -(P.' * g);
            lam = lam - P.' * (g + B_F.' * lam);
            r_d = g + B_F.' * lam;
            ex  = 4 * ep * (nnz_c(free) + 2) .* ...
                  (c1 + 2 * a * abs(d_r) + B_abs(:, free).' * abs(lam));
            p   = p + P * (w - B * u_r) - nul(r_d, ex) / (2 * a);
        end
    elseif rows
        % (alpha = 0) from a point that meets the rows: descend along
        % -N*N'*s_F, which keeps them
        p   = -nul(s_f, 0);
        lim = Inf;
    end
    [~, t_u] = t_cell(u);
    % rounding level of a step on a free cell: t_j, or B_F^+ applied to the
    % tolerances of the rows (a direction: its noise is set to 0)
    acc = t_u;
    ow  = own(u);
    acc(free) = max(acc(free), ow(free) + P_abs * e_row(u));
    if any(isnan(p) | (p ~= 0))
        if isfinite(lim), thr = acc; else, thr = zeros(n, 1); end
        [tau, jb, kind] = ratio_test_(u, p, u0, lb, ub, s, free, lim, thr);
        if ~isfinite(tau), u_out = []; reason = 'unbounded'; return; end
        u_t = u;
        u_t(free) = u(free) + tau * p;
        u(free) = min(max(u_t(free), lb(free)), ub(free));
        if jb > 0
            move(jb, kind, t_u(jb));
            continue;
        end
        % a full step: free cells on (or by noise across) a bound or their
        % kink are fixed there, and the rows are met again; a cell released
        % for the rows only if across
        [t_c1, t_u] = t_cell(u);
        t_b  = t_c1; t_b(need) = 0;
        t_k  = t_u;  t_k(need) = 0;
        l_lb = free & isfinite(lb) & (u_t - lb <= t_b);
        l_ub = free & isfinite(ub) & (ub - u_t <= t_b) & ~l_lb;
        l_k  = free & ~(l_lb | l_ub) & (s .* (u_t - u0) <= t_k);
        if any(l_lb | l_ub | l_k)
            for j = find(l_lb | l_ub | l_k).'
                if l_lb(j), kd = 'lb'; elseif l_ub(j), kd = 'ub';
                else, kd = 'kink'; end
                move(j, kd, t_u(j));
            end
            continue;
        end
        if a == 0, continue; end                       % descend further
        acc = t_u;
        ow  = own(u);
        acc(free) = max(acc(free), ow(free) + P_abs * e_row(u));
    end
    % multipliers of the free conditions (consistent at a full step)
    d   = u - u0;
    g_F = 2 * a * d(free) + c1 * s(free);
    if n_F > 0, lam = -(P.' * g_F); else, lam = zeros(m, 1); end
    for q = 1:2                                        % refinement
        if n_F > 0, lam = lam - P.' * (g_F + B_F.' * lam); end
    end
    % rounding level of each condition: of its own terms, of lambda (B_F^+'
    % applied to that of the free conditions) and 2*alpha*acc_j
    T_F = (nnz_c(free) + 2) .* (c1 + 2 * a * abs(d(free)) + ...
                                B_abs(:, free).' * abs(lam));
    PT  = P_abs.' * T_F;
    if isempty(PT), PT = zeros(m, 1); end
    v   = B.' * lam;
    e   = viol_abs(v, d, s, t_u) ./ allow(lam);
    e_nfix = e(~free);
    if max([e_nfix; 0]) > 1 && m > 0
        % lambda is not unique: the null space of B_F' (with the cutoff of
        % B_F^+)
        k_U = size(U_k, 2);
        if n_F > 0 && k_U > 0
            [Qf, ~] = qr(U_k);
            N = Qf(:, (k_U + 1):m);
        else
            N = eye(m);
        end
        if size(N, 2) > 0
            dl = lp_abs(N, v, d, t_u);
            if ~isempty(dl)
                % the free conditions refitted
                l2 = lam + dl;
                if n_F > 0, l2 = l2 - P.' * (g_F + B_F.' * l2); end
                v2 = B.' * l2;
                e2 = viol_abs(v2, d, s, t_u) ./ allow(l2);
                % by the sum (as the LP); the free conditions must stay met
                if sum(e2) < sum(e) && ...
                        max([e2(free); 0]) <= max(1, max([e(free); 0]))
                    v = v2;
                    e = e2;
                end
            end
        end
    end
    if max([e; 0]) <= 1 && ~any(isnan(e))
        if any(abs(w - B * u) > e_row(u))
            u_out = []; reason = 'rows';
            return;
        end
        u_out = u; reason = '';
        return;
    end
    % release the most violated kink or bound condition
    e_nf = e; e_nf(~(kink | at_lb | at_ub)) = -1;
    if bland && any(e_nf > 1)
        j = find(e_nf > 1, 1);
    elseif any(isnan(e_nf))
        j = find(isnan(e_nf), 1);
    else
        [~, j] = max(e_nf);
    end
    if e_nf(j) <= 1, u_out = []; reason = 'free unmet'; return; end
    % the move of u_j (alpha = 0): inwards from a bound
    if kink(j)
        s(j) = -sign(v(j) + 2 * a * d(j));
        kink(j) = false;
        dir_j = s(j);
    elseif at_lb(j)
        % (a bound within t_j of the anchor: d_j follows the move)
        if abs(lb(j) - u0(j)) > t_u(j), s(j) = sign(lb(j) - u0(j));
        else, s(j) = 1; end
        at_lb(j) = false;
        dir_j = 1;
    else
        if abs(ub(j) - u0(j)) > t_u(j), s(j) = sign(ub(j) - u0(j));
        else, s(j) = -1; end
        at_ub(j) = false;
        dir_j = -1;
    end
    o_F = free;                                        % the other free cells
    free(j) = true;
    if a == 0
        % a simplex-like step: u_j moves by s_j, the other free cells keep
        % the rows (if they can), then the ratio test; the entries at the
        % noise a_tiny of A_k add up to a_tiny*(||p_o||_1 + 1) to a row
        B_j = B(:, j);
        p_o = -(P * B_j) * dir_j;
        r_o = B_F * p_o + B_j * dir_j;
        t_o = 1e-9 * (abs(B_F) * abs(p_o) + abs(B_j)) + ...
              a_tiny * (sum(abs(p_o)) + 1);
        if any(abs(r_o) > t_o)
            u_out = []; reason = 'locked';
            return;
        end
        p_all = zeros(n, 1);
        p_all(o_F) = p_o;
        p_all(j)   = dir_j;
        % rounding level of p_o: B_F^+ applied to the column of u_j
        thr = zeros(n, 1);
        thr(o_F) = 10 * ep * (nnz_c(j) + size(V_k, 2) + 1) * ...
                   (P_abs * abs(B_j));
        [tau, jb, kind] = ratio_test_(u, p_all(free), u0, lb, ub, s, ...
                                      free, Inf, thr);
        if ~isfinite(tau), u_out = []; reason = 'unbounded'; return; end
        u(free) = min(max(u(free) + tau * p_all(free), lb(free)), ub(free));
        if jb > 0
            [~, t_uj] = t_cell(u);
            move(jb, kind, t_uj(jb));
        end
    end
end

    function e = e_row(v)
        % rounding level of each row of B*u = w at v
        e = 10 * ep * (nnz_r + 1) .* (B_abs * abs(v) + abs(w)) + floor_row(v);
    end
    function o = own(v)
        o = 4 * ep * (abs(v) + abs(u0));
    end
    function [tb, tk] = t_cell(v)
        % rounding level of each cell at v on a bound (of its value) and on
        % its kink (also of its anchor), plus the largest move that keeps
        % each of its rows within its tolerance
        if m > 0
            R = e_row(v) .* B_inv;
            R(~big) = Inf;
            rho = min(R, [], 1).';
        else
            rho = Inf(n, 1);
        end
        rho(~isfinite(rho)) = 0;
        tb = 4 * ep * abs(v) + rho;
        tk = own(v) + rho;
    end
    function move(j, kind, r)
        % fix the free cell j on its constraint (lb, ub or kink); a kink
        % within r of a bound goes on the bound, whose condition at
        % d_j = 0 admits any xi_j in [-1, 1]
        free(j) = false;
        if strcmp(kind, 'kink') && abs(u0(j) - lb(j)) <= r
            kind = 'lb';
        elseif strcmp(kind, 'kink') && abs(ub(j) - u0(j)) <= r
            kind = 'ub';
        end
        switch kind
            case 'lb', at_lb(j) = true; u(j) = lb(j);
            case 'ub', at_ub(j) = true; u(j) = ub(j);
            otherwise, kink(j) = true; u(j) = u0(j);
        end
    end
    function y = nul(x, ex)
        % N*N'*x = x - V_k*V_k'*x with its entries at the rounding level of
        % their terms (ex: that of x) set to 0, as 1/(2*alpha) times such
        % noise is not a step
        ex = ex(:) .* ones(numel(x), 1);
        y  = x - V_k * (V_k.' * x);
        rnd = ex + V_abs * (V_abs.' * ex) + 2 * ep * ...
              (abs(x) + V_abs * (n_V .* (V_abs.' * abs(x))));
        y(~(abs(y) > rnd)) = 0;
    end
    function al = allow(l)
        % >= the smallest float (alpha = 1: 0/0 for a cell in no row, at u0)
        al = max(4 * ep * ((nnz_c + 2) .* (c1 + 2 * a * abs(d) + ...
                 B_abs.' * abs(l)) + B_abs.' * PT) + 2 * a * acc, realmin);
    end
    function e = viol_abs(v, d, s, t_j)
        % violation of each KKT condition in absolute (gradient) units, for
        % v = B'*lambda; at a bound within t_j of the anchor, xi_j is free in
        % [-1, 1] and the most favorable value is taken
        e = zeros(n, 1);
        ef = abs(c1 * s + 2 * a * d + v);
        e(free) = ef(free);
        ek = max(abs(v + 2 * a * d) - c1, 0);
        e(kink) = ek(kink);
        xi_l = ones(n, 1); xi_l(d < -t_j) = -1;
        xi_h = -ones(n, 1); xi_h(d > t_j) = 1;
        el = max(-(2 * a * d + c1 * xi_l + v), 0);
        e(at_lb) = el(at_lb);
        eh = max(2 * a * d + c1 * xi_h + v, 0);
        e(at_ub) = eh(at_ub);
    end
    function dl = lp_abs(N, v, d, t_j)
        % shift lambda by N*t (N spans the null space of B_F', which leaves
        % the free conditions unchanged) to minimize the sum of the
        % violations of the kink and bound conditions. The large part of t
        % is removed first by least squares on the centers of the
        % conditions, and the conditions that the LP leaves active (within
        % its tolerance of 1e-10) are then met by least squares to the
        % rounding level. Returns N*t or []
        G  = B.' * N;
        h  = v + 2 * a * d;
        xl = ones(n, 1); xl(d < -t_j) = -1;
        xh = -ones(n, 1); xh(d > t_j) = 1;
        nf = kink | at_lb | at_ub;
        dl = [];
        if ~any(nf), return; end
        % centers: 0 for a kink, a multiplier of +-(1 - alpha) at a bound
        tgt = -c1 - c1 * xh;
        tgt(at_lb) = c1 - c1 * xl(at_lb);
        tgt(kink) = 0;
        t0 = helpers_('lstsq', G(nf, :), tgt(nf) - h(nf));
        r  = h + G * t0;
        Gm  = [G(kink, :); -G(kink, :); -G(at_lb, :); G(at_ub, :)];
        rhs = [c1 - r(kink); c1 + r(kink); r(at_lb) + c1 * xl(at_lb); ...
               -(r(at_ub) + c1 * xh(at_ub))];
        % the sum of the violations, not their largest (a minimax lambda
        % shares an unavoidable violation with conditions that could be met,
        % and the release then cycled); min sum(z) s.t. Gm*t - z <= rhs,
        % z >= 0 (linprog, dual simplex)
        k   = numel(rhs);
        n_t = size(N, 2);
        t   = [];
        if ~helpers_('toolbox', 'linprog')             % (no toolbox)
            [x, st] = lp_simplex_([zeros(n_t, 1); ones(k, 1)], ...
                                  [Gm, -eye(k)], rhs, n_t);
            if st == 0, t = x(1:n_t); end
        else
            ws = warning('off', 'all');                % (not passed on)
            try
                opts = lp_opts_('ConstraintTolerance', 1e-10, ...
                                'OptimalityTolerance', 1e-10);
                [x, ~, flag] = linprog([zeros(n_t, 1); ones(k, 1)], ...
                                       [Gm, -eye(k)], rhs, [], [], ...
                                       [-Inf(n_t, 1); zeros(k, 1)], [], opts);
                if flag == 1 && ~isempty(x), t = x(1:n_t); end
            catch
                t = [];
            end
            warning(ws);
        end
        if isempty(t), dl = N * t0; return; end
        % the conditions at their limit (within the tolerance of the LP)
        act = abs(Gm * t - rhs) <= 1e-9 * (abs(Gm) * abs(t) + abs(rhs) + c1);
        if any(act)
            t_r = t + helpers_('lstsq', Gm(act, :), rhs(act) - Gm(act, :) * t);
            if sum(max(Gm * t_r - rhs, 0)) <= sum(max(Gm * t - rhs, 0))
                t = t_r;
            end
        end
        dl = N * (t0 + t);
    end
end

function [tau, j, kind] = ratio_test_(u, p, u0, lb, ub, s, free, lim, thr)
% largest step tau <= lim along p (on the free set) before a free u_j
% reaches a bound or its kink; the blocking index (0 if none) and its kind
% (the first index, then a bound before the kink). A component |p_j| <=
% thr_j (rounding level of the step) does not block
idx = find(free);
u_f = u(idx); l_f = lb(idx); h_f = ub(idx);
p   = p(:);
ok  = (p ~= 0) & (abs(p) > thr(idx));                  % (NaN: false)
t_l = Inf(numel(idx), 1); t_h = t_l; t_k = t_l;
c = ok & (p < 0) & isfinite(l_f); t_l(c) = (l_f(c) - u_f(c)) ./ p(c);
c = ok & (p > 0) & isfinite(h_f); t_h(c) = (h_f(c) - u_f(c)) ./ p(c);
sf = s(idx);
c = ok & (sf .* p < 0); t_k(c) = (u0(idx(c)) - u_f(c)) ./ p(c);
T = [t_l, t_h, t_k].';                                 % (l, h, k) each
T = max(T(:), 0);
if isempty(T) || ~(min(T) < lim)
    tau = lim; j = 0; kind = '';
    return;
end
[tau, i] = min(T);
j = idx(floor((i - 1) / 3) + 1);
kinds = {'lb', 'ub', 'kink'};
kind = kinds{mod(i - 1, 3) + 1};
end
% an extra line to even the total number
