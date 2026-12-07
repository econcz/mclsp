function r = row_ratio_(A, w, u, floor_row)
% ROW_RATIO_ Largest ratio of the error of a row of A*u = w to its rounding
% level, 10*eps*(n_i + 1)*(|A|*|u| + |w|)_i + floor_row(u)_i (n_i: the
% entries of row i above the noise n*eps*max|A|, n = max(size(A));
% floor_row a function handle); <= 1: every row met in its own terms.
A_abs = abs(A);
u = u(:); w = w(:);
nnz_r = sum(A_abs > max([size(A), 0]) * eps * max([A_abs(:); 0]), 2);
tol = 10 * eps * (nnz_r + 1) .* (A_abs * abs(u) + abs(w)) + floor_row(u);
r = max([abs(A * u - w) ./ max(tol, realmin); 0]);
end
