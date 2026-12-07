function [x, st] = lp_simplex_(c, G, h, nf)
% LP_SIMPLEX_ min c'*x subject to G*x <= h, x_1, ..., x_nf free and the
% others >= 0: the linear programs of the polishes without the
% Optimization Toolbox (the counterpart of linprog, of HiGHS in rclsp and
% of scipy's linprog in pyclsp; ported from the toolbox-free clspl2 of
% Stata), by a dense bounded-variable two-phase simplex method (lpstd_) on
% the coefficients of G above 1e-9 (smaller ones are 0, as in HiGHS). With
% fewer columns than rows and without a column x_j >= 0 that is negative in
% every row (which gives a feasible start of the primal; the dual of
% min s s.t. G*t - s <= h has a zero right-hand side and cycled at its
% degenerate vertices), it is solved on the dual, min h'*y s.t.
% -G_F'*y = c_F, -G_N'*y <= c_N, y >= 0, where a column of G_N with the
% single entry -1 (in row i) is the bound y_i <= c_j, not a row (x = -pi,
% the multipliers of its optimal basis, solved from its columns; such an
% x_j = max(0, (G*x)_i + x_j - h_i)); else on the primal (x = x+ - x- for
% the free part, the basic solution solved from its columns). Returns x
% and st = 0 if optimal, else 1.
c = c(:); h = h(:);
[m, n] = size(G);
nn = n - nf;
x = zeros(n, 1);
if m == 0                                              % no rows: x = 0
    st = double((nf > 0 && any(c(1:nf) ~= 0)) || any(c < 0));
    return;
end
% coefficients of at most 1e-9 are 0 (as HiGHS, small_matrix_value): with
% each row divided by its largest coefficient, rounding noise of 1e-17
% became a coefficient of order 1, and lambda was shifted by 1e17
Gs = G .* (abs(G) > 1e-9);
% bound columns: x_j >= 0 with the single entry -1 in a row of its own
bc = zeros(n, 1);
rb = zeros(m, 1);
for j = nf + 1:n
    if c(j) < 0 || sum(Gs(:, j) ~= 0) ~= 1, continue; end
    i = find(Gs(:, j) ~= 0, 1);
    if Gs(i, j) ~= -1 || rb(i), continue; end
    bc(j) = i;
    rb(i) = j;
end
nr = n - sum(bc > 0);                                  % rows of the dual
jp = false;                                            % a column < 0 in all
for j = nf + 1:n, jp = jp || all(Gs(:, j) < 0); end    % rows
if nr < m && ~jp                                       % the dual
    rows_d = find(bc == 0);
    ub = Inf(m, 1);
    for i = 1:m, if rb(i), ub(i) = c(rb(i)); end, end
    Ae = -Gs.';
    Ae = Ae(rows_d, :);
    b_d = c(rows_d);
    slk = zeros(nr, 1);
    for j = 1:nr                                       % slacks of x_j >= 0
        if rows_d(j) > nf
            Ae = [Ae, double((1:nr).' == j)];          %#ok<AGROW>
            slk(j) = size(Ae, 2);
        end
    end
    ub = [ub; Inf(size(Ae, 2) - m, 1)];
    cost = [h; zeros(size(Ae, 2) - m, 1)];
    [s, basis, kr] = lpstd_(Ae, b_d, cost, ub, slk, []);
    if s, st = 1; return; end
    ik = find(kr);
    pi = zeros(nr, 1);                                 % (every row redundant:
    if ~isempty(ik)                                    % pi = 0)
        pi(ik) = solve_(Ae(ik, basis).', cost(basis));
    end
    if any(~isfinite(pi)), st = 1; return; end
    x(rows_d) = -pi;
    for j = nf + 1:n
        if ~bc(j), continue; end
        x(j) = max(0, Gs(bc(j), :) * x - h(bc(j)));
    end
    st = 0;
    return;
end
% the primal: x = (x+ - x- of the free part, the others), slacks
Ae = [Gs(:, 1:nf), -Gs(:, 1:nf), Gs(:, nf + 1:n), eye(m)];
cost = [c(1:nf); -c(1:nf); c(nf + 1:n); zeros(m, 1)];
N0 = size(Ae, 2);
jp = [];                                               % a column < 0 in all
for j = 2 * nf + 1:2 * nf + nn                         % rows (see lpstd_)
    if all(Ae(:, j) < 0), jp = j; break; end
end
[s, basis, kr] = lpstd_(Ae, h, cost, Inf(N0, 1), ...
                        (2 * nf + nn) + (1:m).', jp);
if s, st = 1; return; end
ik = find(kr);
xs = zeros(N0, 1);
if ~isempty(ik)
    xB = solve_(Ae(ik, basis), h(ik));
    if any(~isfinite(xB)), st = 1; return; end
    xs(basis) = xB .* (xB > 0);
end
x = [xs(1:nf) - xs(nf + 1:2 * nf); xs(2 * nf + 1:2 * nf + nn)];
st = 0;
end

function x = solve_(A, b)
% A \ b, NaN for a singular A (as Mata's lusolve), without a warning
state = warning('off', 'MATLAB:singularMatrix');
state2 = warning('off', 'MATLAB:nearlySingularMatrix');
octave = exist('OCTAVE_VERSION', 'builtin') == 5;     % (MATLAB rejects
if octave, state3 = warning('off', 'Octave:singular-matrix'); end  % the id)
x = A \ b;
if octave, warning(state3); end
warning(state2); warning(state);
if rcond(A) < eps, x(:) = NaN; end
end

function [st, basis, kr] = lpstd_(A, b, cost, ub, slk, jp)
% min cost'*v s.t. A*v = b, 0 <= v <= ub (Inf for no upper bound), by a
% dense bounded-variable two-phase simplex method on the rows of A divided
% by their largest coefficients (simplex_): slk_i is a column with a
% coefficient of 1 in row i only (0 if none), basic at the start for
% b_i >= 0; the other rows start with an artificial variable (phase I),
% which is then pivoted out (a row without another pivot is redundant and
% dropped). If every row has a slack and jp is a column with negative
% coefficients in all rows, it is pivoted in at the row of the most
% negative ratio instead, which makes the start feasible without a phase I
% (e.g. the variable s of min s s.t. G*t - s <= h). Returns st (0 if
% optimal, else 1), the basis and the rows kept kr
[m, N0] = size(A);
b = b(:); slk = slk(:);
rs = max(abs(A), [], 2);
rs = rs + (rs <= 0);
sg = b < 0;
As = (A ./ rs) .* (1 - 2 * sg);
bs = abs(b ./ rs);
cs = cost(:);
us = ub(:);
for i = 1:m                                            % the slack columns
    if ~slk(i), continue; end                          % keep their 1 (their
    As(:, slk(i)) = As(:, slk(i)) * rs(i);             % costs and bounds
    cs(slk(i)) = cs(slk(i)) * rs(i);                   % follow)
    if isfinite(us(slk(i))), us(slk(i)) = us(slk(i)) / rs(i); end
end
if ~isempty(jp) && all(slk > 0) && any(sg)             % a feasible start by
    As = A ./ rs;                                      % one pivot on jp
    bs = b ./ rs;
    for i = 1:m
        As(:, slk(i)) = As(:, slk(i)) * rs(i);
        if isfinite(us(slk(i))), us(slk(i)) = ub(slk(i)) / rs(i); end
    end
    k = find(bs < 0);
    i = k(1);
    for j = 2:numel(k)
        if bs(k(j)) / As(k(j), jp) > bs(i) / As(i, jp), i = k(j); end
    end
    basis = slk;
    kr = true(m, 1);
    atub = false(N0, 1);
    T = As;
    xb = bs - (bs(i) / T(i, jp)) * T(:, jp);
    xb(i) = bs(i) / T(i, jp);
    pr = T(i, :) / T(i, jp);
    T = T - T(:, jp) * pr;
    T(i, :) = pr;
    basis(i) = jp;
    xb = xb .* (xb > 0);
    [s, ~, ~, basis] = simplex_(T, xb, basis, cs, us, atub, Inf);
    st = double(s ~= 0);
    return;
end
nd = (slk == 0) | sg;                                  % an artificial
ia = find(nd);
na = numel(ia);
basis = slk;
basis(ia) = N0 + (1:na).';
kr = true(m, 1);                                       % rows kept
atub = false(N0 + na, 1);
xb = bs;
if na                                                  % phase I
    I = eye(m);
    T = [As, I(:, ia)];
    % (stopped once the artificials are 0: at a degenerate start, e.g. a
    % zero right-hand side, the iterations cycled at 0)
    stop = 1e-9 * max([1; bs]);
    [s, T, xb, basis, atub] = simplex_(T, xb, basis, ...
        [zeros(N0, 1); ones(na, 1)], [us; Inf(na, 1)], atub, stop);
    if s || sum((basis > N0) .* xb) > stop, st = 1; return; end
    for i = 1:m                                        % artificials out
        if basis(i) <= N0, continue; end
        cand = (abs(T(i, 1:N0)) > 1e-9).';
        cand(basis(basis <= N0)) = false;
        if any(cand)
            j = find(cand, 1);
            pr = T(i, :) / T(i, j);
            T = T - T(:, j) * pr;
            T(i, :) = pr;
            if atub(j), xb(i) = us(j); else, xb(i) = 0; end % its value is kept
            atub(j) = false;
            basis(i) = j;
        else
            kr(i) = false;                             % a redundant row
        end
    end
    T = T(kr, 1:N0);
    xb = xb(kr);
    basis = basis(kr);
    atub = atub(1:N0);
else
    T = As;
end
[s, ~, ~, basis] = simplex_(T, xb, basis, cs, us, atub, Inf);  % phase II
st = double(s ~= 0);
end

function [st, T, xb, basis, atub] = simplex_(T, xb, basis, cost, ub, ...
                                             atub, stop)
% bounded-variable primal simplex iterations on the tableau T = B^-1*A with
% the basic values xb, the nonbasic variables at 0 or (atub) at their
% upper bound ub (Inf for none), for min cost'*v (Dantzig's rule, Bland's
% rule after 20 degenerate steps); an entering variable that reaches its
% own bound first is flipped without a pivot. Phase I stops once the
% objective (of the basic variables) is at most `stop` (Inf: no stop).
% Returns st = 0 if optimal, 2 if unbounded, 3 at the iteration limit
[m, N] = size(T);
it_max = 50 * (m + N) + 100;
stall = 0;
bland = false;
tol_c = 1e-11 * max([1; abs(cost)]);
for it = 1:it_max                                      %#ok<FXUP>
    if isfinite(stop) && cost(basis).' * xb <= stop
        st = 0;
        return;
    end
    rc = (cost.' - cost(basis).' * T).';
    cand = (~atub & (rc < -tol_c) & (ub ~= 0)) | (atub & (rc > tol_c));
    cand(basis) = false;
    if ~any(cand), st = 0; return; end
    if bland
        col = find(cand, 1);
    else
        ar = abs(rc); ar(~cand) = -Inf;
        [~, col] = max(ar);
    end
    if atub(col), dl = -1; else, dl = 1; end           % the direction
    cv = T(:, col);
    th = ub(col);                                      % its own bound
    % the ratio test: a basic variable that reaches 0 (a > 0) or its upper
    % bound (a < 0) first, ties to the smallest basic index
    a = dl * cv;
    ps = a > 1e-11;
    ub_b = ub(basis);
    ng = (a < -1e-11) & isfinite(ub_b);
    lims = Inf(m, 1);
    lims(ps) = xb(ps) ./ a(ps);
    lims(ng) = (ub_b(ng) - xb(ng)) ./ (-a(ng));
    lims(lims < 0) = 0;
    row = 0;
    up = false;
    lm = min([lims; Inf]);
    thr = th;                                          % (Inf: any limit)
    if isfinite(th), thr = th - 1e-12 * (1 + abs(th)); end
    if lm < thr
        rr = find(lims <= lm + 1e-12 * (1 + abs(lm)));
        row = rr(1);
        for k = 2:numel(rr)
            if basis(rr(k)) < basis(row), row = rr(k); end
        end
        th = lims(row);
        up = a(row) < 0;
    end
    if isinf(th), st = 2; return; end                  % unbounded
    xb = xb - (th * dl) * cv;
    if th <= 1e-14, stall = stall + 1; else, stall = 0; end
    if stall > 20, bland = true; end
    if ~row                                            % a bound flip
        atub(col) = ~atub(col);
        continue;
    end
    if dl > 0, val = th; else, val = ub(col) - th; end % the entering value
    atub(basis(row)) = up;                             % (the leaving one)
    pr = T(row, :) / T(row, col);
    T = T - T(:, col) * pr;
    T(row, :) = pr;
    xb(row) = val;
    atub(col) = false;
    basis(row) = col;
end
st = 3;
end
% an extra line to even the total number
