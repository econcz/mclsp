function model = clsp(varargin)
%CLSP Convex Least Squares Programming (CLSP) estimator.
%     model = clsp('problem', '', 'C', [], 'S', [], 'M', [], 'b', B, 'm', [], 'p', [], ...
%                  'i', 1, 'j', 1, 'zero_diagonal', false, 'r', 1, 'Z', [], 'rcond', [], ...
%                  'tolerance', [], 'iteration_limit', [], 'final', [], 'alpha', [], ...
%                  'cond_tolerance', [], 'bounds', [], 'slack_sign', [], 'scale', [], ...
%                  'solver', [])
%     model = clsp_solve(model, 'Name', Value, ...)
%
%   clsp solves the Convex Least Squares Programming (CLSP) problem and
%   returns the fitted model as a struct; clsp_solve refits an existing
%   model with the same options. The options are name-value pairs and
%   correspond by name to the arguments of CLSP().solve() in pyclsp and of
%   clsp() in rclsp; [] keeps the default (or, in clsp_solve, the stored
%   value).
%
%   This function performs a two-step estimation:
%   (1) a pseudoinverse-based solution using either the Moore-Penrose or
%   Bott-Duffin inverse, optionally iterated for refinement and, if 'bounds'
%   or 'slack_sign' are set, computed by bounded-variable least squares;
%   (2) a convex-programming correction using Lasso, Ridge or Elastic Net
%   regularization (if enabled).
%
%   Please note that the rows of C are least-squares rows (soft), like the
%   rows of M: in an inconsistent system, the fit of the C rows is traded
%   off against the fit of the M rows. Only 'bounds' and the sign of the S
%   slacks ('slack_sign') are enforced exactly; a signed slack does not make
%   its row a hard equality or inequality. A hard-constraint mode (C*x + S*y
%   = b_C imposed exactly) is not implemented. See How CLSP Works for the
%   mathematical details.
%
%   Options:
%
%     'problem' : char, default = ''
%       Structural template for matrix construction: "ap" or "tm"
%       (allocation/tabular matrix problem), "cmls" or "rp"
%       (constrained-model least squares, requires both C and M), anything
%       else (general problem with user-defined C and/or M). The type is
%       recognized by a substring of the lower-cased string.
%
%     'C', 'S', 'M' : numeric matrix or []
%       Blocks of the design matrix A = [C | S; M | Q]. For AP, C is
%       constructed automatically and known values are specified in M; a
%       supplied C with m*p columns is appended below the row and column
%       sums. A scalar C or M is read as a 1 x 1 matrix.
%
%     'b' : numeric vector
%       Right-hand side, one entry per row of A (for AP: the row sums, the
%       column sums, the rows of a supplied C, and the rows of M; the zeros
%       of zero_diagonal are appended automatically). Required for a new
%       specification; in a refit, a new b replaces the stored one.
%
%     'm', 'p' : integer or []
%       Dimensions of X in R^{mxp}, relevant for AP. x is the row-major
%       vectorization of X and is returned as an m x p matrix. In other
%       problems, they only set the shape of x: m*p (or m or p alone, a
%       divisor) must match the number of columns of C and M, and both must
%       be positive whole numbers (else an mclsp:input error).
%
%     'i', 'j' : integer, default = 1
%       Grouping sizes for row and column sum constraints in AP (each
%       row-sum row covers i consecutive rows of X, each column-sum row
%       covers j consecutive columns; m and p must be divisible by i and j).
%
%     'zero_diagonal' : logical, default = false
%       If true, adds model rows x_kk = 0 for the diagonal of X in AP
%       (least-squares rows, appended to M and b_M in this order; no row is
%       merged or removed, so a known diagonal cell in M and its row x_kk =
%       0 are both fitted). For an exact zero, use bounds with lo = hi = 0
%       for these cells.
%
%     'r' : integer, default = 1
%       Number of refinement iterations for the pseudoinverse-based
%       estimator (>= 1; used only if M rows are present). When r > 1, the
%       slack block Q is set to diag(-sign(e_M)), where e_M = b_M - M*x is
%       the model-row residual, whose entries with |e_i| <=
%       tolerance*max(||b||_2, ||M*x||_2) are treated as exact zeros (see
%       Residual-Sign Refinement).
%
%     'Z' : numeric matrix or []
%       A symmetric idempotent matrix (projector) defining the subspace for
%       Bott-Duffin pseudoinversion, of size (n + s) x (n + s). If [], the
%       identity matrix is used (Moore-Penrose). With bounds, slack_sign or
%       scale, Z must be diagonal (0/1).
%
%     'rcond' : numeric, logical or [], default = []
%       Relative cutoff on the singular values of A*Z that defines A_k, used
%       in the first step, for w* and rho, and in the constraint of the
%       second step. false (the initial value, used when []):
%       sqrt(max(size(A))*eps); true: tolerance; a number: the given cutoff,
%       finite and in [0, 1) (NaN, Inf, a negative value or a value >= 1,
%       which would discard every singular value, raise an mclsp:input
%       error).
%
%     'tolerance' : numeric or [], default = [] (sqrt(eps))
%       Convergence tolerance for the NRMSE change between refinement
%       iterations. It also scales the rounding threshold for e_M, the bound
%       and KKT tolerances of the bounded first step, the tie threshold of
%       clsp_cv_alpha, and the bound tolerance of the second-step
%       verification, tol_v = sqrt(tolerance)*s_u. It must be a finite
%       positive number (else an mclsp:input error).
%
%     'iteration_limit' : integer or [], default = [] (50)
%       Limit of the refinement loop (r > 1), which stops as soon as the
%       number of iterations exceeds iteration_limit; with bounds or
%       slack_sign, also the maximum number of passes of the bounded first
%       step (in each refinement iteration), after which the lsqlin fallback
%       is used. A positive whole number; very large values (e.g. 1e300)
%       mean no practical limit.
%
%     'final' : logical or [], default = [] (true)
%       If true, the convex program of the second step is solved (see Step
%       2): z minimizes a weighted L1/L2 norm around zhat0 subject to A_k*z
%       = w* and to bounds and slack_sign; a feasible anchor is returned
%       without a solver; the solution is verified with tol_v, and for alpha
%       = 1 it is polished on its active set. On failure, z = zhat is
%       returned with a warning.
%
%     'alpha' : numeric or [], default = [] (1)
%       Regularization parameter (weight) of the second step, a single value
%       in [0, 1]: alpha = 0 Lasso (L1 norm), alpha = 1 Tikhonov
%       regularization/Ridge (L2 norm), 0 < alpha < 1 Elastic Net, whose
%       effect depends on the units of x (see Limitations). A vector raises
%       an mclsp:input error (the selection by NRMSE was removed, since all
%       alpha attain the same residual; use clsp_cv_alpha), as do NaN, Inf,
%       non-numeric and out-of-range values. The endpoints are exact (no
%       rounding to 0 or 1). alpha is not used if final is false.
%
%     'cond_tolerance' : numeric or [], default = [] (1e-14)
%       Singular-value cutoff for the custom condition number function.
%
%     'bounds' : [], [lo hi] or an n x 2 matrix, default = []
%       Bounds on the variables x, enforced in the first step by
%       bounded-variable least squares on A_k (see Bounds and Signed Slacks)
%       and imposed as constraints in the second step. One of: [] (no
%       bounds); [lo hi] (the same bounds for all x); an n x 2 matrix with
%       one row per variable (one pair per x variable, i.e. per column
%       shared by C and M). +-Inf denotes an unbounded side, and [-Inf Inf]
%       gives the same results as no bounds; lo <= hi is required and NaN is
%       rejected. The bounds apply to x only (the slacks are restricted by
%       slack_sign) and require a diagonal (0/1) Z. The coordinates excluded
%       by Z (Z_jj = 0) are 0 in the first step, so their bounds must admit
%       0 (lo <= 0 <= hi), otherwise an mclsp:input error is raised.
%
%     'slack_sign' : logical or [], default = [] (false)
%       If true, the slack variables of the S block must be >= 0, i.e. S_ii
%       = +1 encodes <= and S_ii = -1 encodes >= (enforced in the same way
%       as bounds, requiring a diagonal (0/1) Z). The constraint rows remain
%       least-squares rows, fitted exactly on their feasible side and in
%       least squares on their infeasible side (see Example 3). The residual
%       slacks (Q) are never constrained.
%
%     'scale' : logical or [], default = [] (false)
%       If true, the columns of A*Z are equilibrated: both steps are solved
%       for A*Z*D with D = diag(1/||(A*Z)_j||_2) (1 for zero columns) in the
%       variables u = D^-1z (with the bounds divided accordingly), and z =
%       D*u is returned. rcond, rank and sv_discarded then refer to the
%       singular values of A*Z*D, and the minimum-norm selection (zhat0,
%       Step 2 with alpha = 1) and the Step 2 norms are taken in u, i.e. in
%       ||D^-1z||_2, so that the estimate of an underdetermined problem can
%       differ from the unscaled one. Requires a diagonal (0/1) Z. The
%       setting is stored and used by the diagnostic refits. See
%       Limitations.
%
%     'solver' : char or [], default = []
%       The solver of the second step: 'quadprog' (alpha > 0), 'linprog'
%       (alpha = 0) or 'dual newton' (alpha = 1, the exact dual semismooth
%       Newton method of mclspl2, which needs no toolbox); by default
%       linprog for alpha = 0 and quadprog for alpha > 0, retried with the
%       dual Newton method at alpha = 1. A given solver disables the retry.
%       quadprog and linprog (and the lsqlin fallback of Step 1) require the
%       Optimization Toolbox; without it, use alpha = 1 with 'dual newton'
%       or the toolbox-free mclspl2 (https://github.com/econcz/mclspl2).
%
%   In clsp_solve, an option that is not given keeps the stored setting, and
%   without 'C', 'M' and ('m', 'p') the stored specification (A_base, i.e. A
%   without Q) is reused, with a new 'b' if given. The settings final,
%   rcond, tolerance, iteration_limit, Z, bounds, slack_sign and scale and
%   the fit specification (problem, C, S, M, m, p, i, j, zero_diagonal,
%   stored in spec) are kept in the model and reused by the refits of
%   clsp_corr, clsp_ttest with 'simulate' and clsp_cv_alpha.
%
%   Errors and warnings:
%
%   An error with the identifier mclsp:input is raised for malformed or
%   inconsistent inputs (see Errors), including complex or non-numeric data,
%   malformed 'bounds', unknown options and flags that are not a single
%   true/false. A warning with the identifier mclsp:warn is issued if the
%   bounded first step does not converge (cycle, 'iteration_limit' or failed
%   KKT verification; the lsqlin fallback is then used) or if the second
%   step falls back to zhat.
%
%   The model struct:
%
%   The model returned by clsp is a struct; its fields have the names of the
%   attributes of the pyclsp class:
%
%     A, A_base - design matrix [C S 0; M 0 Q], where Q is empty (r = 1) or
%       diag(-sign(e_M)) (r > 1), and the same matrix without Q, from which
%       every refit starts
%     spec - inputs of the fit specification (a struct): problem, C, S, M,
%       m, p, i, j, zero_diagonal
%     C_idx, S_idx - size [rows columns] of the C block, and the column
%       range [first last] (1-based) of the S block in A (empty if last <
%       first)
%     b, Z - right-hand side and projector
%     rcond, tolerance, iteration_limit, final, alpha, bounds, slack_sign,
%       scale - settings of the fit (bounds as supplied)
%     x_lb, x_ub - normalized lower and upper bounds on x (-Inf/Inf if
%       unbounded)
%     zhat, zhat0 - first-step estimate and the unbounded first-step
%       estimate A_k^+b (for the final Q if r > 1), the anchor of the second
%       step
%     r, r_max - number of refinement iterations performed and requested
%     rank, sv_discarded - effective rank of A*Z (of A*Z*D with 'scale',
%       true) and the singular values at or below the cutoff (empty if none)
%     fixed, fixed_at - logical vector over z of the components at a bound
%       at the termination of the first step, and the first-step pass at
%       which each was fixed (0 = free)
%     z, x, y - final solution (equal to zhat if the second step is disabled
%       or falls back), its variable part (m x p matrix or column vector)
%       and its slack part (the S slacks followed by the residual slacks of
%       Q)
%     rho - smallest residual norm ||b - w*||_2 within the numerical range
%       of A under the bounds (NaN if 'final', false)
%     residual - ||b - A*z||_2 of the returned z with the original A
%     status - struct: step1, rho, final, solver, retry, polish, tol_v,
%       kkt_error, scale, bound_error, eq_error (see Example 11; solver and
%       retry are empty, polish is [] and tol_v is NaN if the second step is
%       skipped)
%     kappaC, kappaB, kappaA - spectral kappa() of C_canon, of A*C_canon^+
%       and of A
%     nrmse, nrmse_partial, r2_partial - NRMSE of the full system, NRMSE and
%       R^2 of the M block (NaN without M rows)
%     z_lower, z_upper, x_lower, x_upper, y_lower, y_upper - heuristic
%       condition-weighted sensitivity bands, z -/+ \|z\|*kappa(A)*||b -
%       A*z||_2 / ||b||_2; no statistical coverage is implied
%     seed - random seed of the Monte Carlo and bootstrap diagnostics
%       (123456789), with which MATLAB's rng is seeded for every call
%     rmsa, rmsa_i, ..., rmsa_failures, nrmse_ttest, nrmse_ttest_failures,
%       cv_alpha_result - results of the diagnostics, stored in the model
%       returned by clsp_corr, clsp_ttest and clsp_cv_alpha
%
%   Example:
%     % AP (TM) 3 x 3 with known row and column sums and x >= 0
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, ...
%                  'b', [6 5 6 3 6 8], 'bounds', [0 Inf]);
%     model.x
%
%   See also CLSP_SOLVE, CLSP_CORR, CLSP_TTEST, CLSP_CV_ALPHA,
%   CLSP_SUMMARY, CLSPL
model = solve_core_(model_(), opts_(defaults_(), varargin, 'clsp'));
end

function d = defaults_()
d = struct('problem', '', 'C', [], 'S', [], 'M', [], 'b', {{}}, ...
           'm', [], 'p', [], 'i', 1, 'j', 1, 'zero_diagonal', false, ...
           'r', 1, 'Z', [], 'rcond', [], 'tolerance', [], ...
           'iteration_limit', [], 'final', [], 'alpha', [], ...
           'cond_tolerance', [], 'bounds', [], 'slack_sign', [], ...
           'scale', [], 'solver', []);
end
