function x = refine_(A, b, solve)
% REFINE_ Least-squares solution x = solve(b) of A*x ~ b, refined once.
%   The residual b - A*x of every row is solved again (iterative
%   refinement), and the correction is kept if no row's residual grows by
%   more than its rounding, 10*eps*(n_i + 1)*(|A|*|x| + |b|)_i (n_i: the
%   nonzero coefficients of row i), and x stays finite. A solve through an
%   orthonormal basis or an SVD of A mixes its rows at the rounding level of
%   the largest ones (a block of rows of 23 next to a row of 8.2e14 was met
%   only to about eps*8.2e14 with OpenBLAS in pyclsp); the correction solves
%   the residual of each row in its own scale. It lies in the range of
%   `solve` (the linear map of a right-hand side to its least-squares
%   solution), so that e.g. a minimum-norm solution stays one.
x   = solve(b);
r_0 = b - A * x;
x_1 = x + solve(r_0);
r_1 = b - A * x_1;
t   = abs(A) * abs(x_1) + abs(b);
n   = sum(A ~= 0, 2) + 1;
if all(isfinite(x_1)) && all(abs(r_1) <= abs(r_0) + 10 * eps * n .* t)
    x = x_1;
end
end
