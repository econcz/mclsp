function model = clsp(varargin)
%CLSP Convex Least Squares Programming (CLSP) estimator.
%   MODEL = CLSP('Name', Value, ...) estimates the linear system A*z = b by
%   the two-step CLSP estimator and returns the fitted model as a struct.
%   CLSP_SOLVE refits an existing model with the same options.
%
%   CLSP solves underdetermined, ill-posed or structurally constrained
%   least-squares problems in two steps: (1) a pseudoinverse estimate
%   (Moore-Penrose, or Bott-Duffin with a projector Z), optionally iterated
%   for refinement and, if 'bounds' or 'slack_sign' are set, computed by
%   bounded-variable least squares; (2) a convex correction by Lasso, Ridge
%   or Elastic Net regularization (if 'final'). mclsp 1.1.0 implements the
%   methodology of pyclsp 5.1.0 and rclsp 3.1.0; the MATLAB-specific
%   differences are listed in the README.
%
%   Syntax
%
%     model = clsp('problem', '', 'C', [], 'S', [], 'M', [], 'b', B, ...
%                  'm', [], 'p', [], 'i', 1, 'j', 1, ...
%                  'zero_diagonal', false, 'r', 1, 'Z', [], ...
%                  'rcond', [], 'tolerance', [], 'iteration_limit', [], ...
%                  'final', [], 'alpha', [], 'cond_tolerance', [], ...
%                  'bounds', [], 'slack_sign', [], 'scale', [], ...
%                  'solver', [])
%     model = clsp_solve(model, 'Name', Value, ...)
%
%   The options are name-value pairs (names are matched exactly, else
%   case-insensitively if unique: 'm' and 'M' differ) and correspond by
%   name to the arguments of clsp() in rclsp and of CLSP().solve() in
%   pyclsp; [] keeps the default (in clsp_solve, the stored value).
%
%   Options
%
%     'problem' : char, default = ''
%       Structural template for the construction of A, recognized by a
%       substring of the lower-cased string ('ap', 'tm', 'cmls' or 'rp'
%       anywhere in it, so that e.g. 'tmp' also selects AP). One of:
%       - 'ap' or 'tm': an allocation or tabular matrix problem. The
%         unknowns are the cells of X (m x p), stored row by row; the
%         row-sum and column-sum rows are built from m, p, i and j, and a
%         supplied C with m*p columns is appended below them; M holds the
%         model rows, e.g. the selection of known cells.
%       - 'cmls' or 'rp': constrained-model least squares (regression-type
%         problems); both C and M are required, e.g. M = a design matrix
%         with b_M = y and C = linear restrictions on the coefficients.
%       - '' or anything else: a general problem with user-defined C
%         and/or M; a missing block is a zero block of conformable size.
%
%     'C', 'S', 'M' : numeric matrix or []
%       Blocks of the design matrix A = [C S 0; M 0 Q]: the constraint
%       rows C (k x n), the coefficients S (k x s) of the slacks y of the
%       constraint rows (e.g. S_ii = +1 for a "<=" row and -1 for a ">="
%       row) and the model rows M (l x n). The rows of C and M are both
%       fitted in the least-squares sense. A scalar C or M is read as a
%       1 x 1 matrix, a logical matrix as 0/1 and a sparse one as dense;
%       complex, non-numeric and N-D arrays raise an mclsp:input error.
%
%     'b' : numeric vector
%       Right-hand side, one entry per row of A (for AP: the row sums, the
%       column sums, the rows of a supplied C, then the rows of M; the
%       zeros of zero_diagonal are appended automatically). Required for a
%       new specification; in a refit, a new b replaces the stored one.
%
%     'm', 'p' : integer or []
%       Dimensions of X (m x p), required for AP; x is the row-major
%       vectorization of X and is returned as an m x p matrix. In other
%       problems, they only set the shape of x: m*p must equal the number
%       of columns of C and M, p alone must divide it, and m alone gives
%       an m x 1 matrix (so it must equal the number of columns). Both
%       must be positive whole numbers (else an mclsp:input error, "m must
%       be a positive whole number.", likewise for p).
%
%     'i', 'j' : integer, default = 1
%       Group sizes of the row-sum and column-sum rows in AP: each row-sum
%       row covers i consecutive rows of X and each column-sum row j
%       consecutive columns. Positive whole numbers that divide m and p,
%       respectively (else an mclsp:input error, e.g. "m = 4 must be
%       divisible by i = 3.").
%
%     'zero_diagonal' : logical, default = false
%       If true, adds the min(m, p) model rows x_kk = 0 for the diagonal of
%       X in AP, appended to M with zeros appended to b. They are
%       least-squares rows; no row is merged or removed, so a known
%       diagonal cell in M and its row x_kk = 0 are both fitted. For an
%       exact zero, use 'bounds' with lo = hi = 0 for these cells.
%
%     'r' : integer, default = 1
%       Number of refinement iterations of the first step (>= 1; used only
%       if M rows are present). For r > 1, the slack block Q is set to
%       diag(-sign(e_M)), e_M = b_M - M*x, whose entries with |e_i| <=
%       tolerance*(|b_M| + |M|*|x|)_i, within the tolerance of the row's
%       own terms, are set to zero (a normwise threshold zeroed the misfit
%       of a small row next to large ones). With scale = false, Q has
%       entries +-1 in any units, so a common rescaling of C, S, M and b
%       can change the estimate for r > 1; with scale = true, it does not.
%       The iteration stops when the NRMSE changes by less than tolerance
%       (or is Inf twice in a row, i.e. sd(b) = 0), after r iterations or
%       when the number of iterations exceeds iteration_limit.
%
%     'Z' : numeric matrix or []
%       A symmetric idempotent matrix (projector) that defines the subspace
%       of the Bott-Duffin inverse, of size (n + s) x (n + s) (all columns
%       of A without Q), checked within tolerance (absolutely: the entries
%       of a projector are at most 1 in absolute value). If [], the stored
%       Z or the identity matrix (Moore-Penrose) is used. bounds,
%       slack_sign and scale require a diagonal (0/1) Z. zhat0, zhat and z
%       lie in the subspace of Z (projected by Z; the coordinates with
%       Z_jj = 0 of a diagonal Z are exactly 0, also in Step 2).
%
%     'rcond' : numeric, logical or [], default = []
%       Relative cutoff on the singular values of A*Z that defines A_k
%       (used in Step 1, for w* and rho and in Step 2):
%       - false (the initial value, kept when []): sqrt(max(m, n)*eps), m
%         the rows of A that are not exactly zero and n its columns;
%       - true: tolerance;
%       - a number: the given cutoff, finite and in [0, 1).
%       Any other value (e.g. NaN, Inf, a negative number or a value >= 1,
%       which would discard every singular value) raises an mclsp:input
%       error.
%
%     'tolerance' : numeric or [], default = [] (sqrt(eps))
%       Convergence tolerance for the NRMSE change between refinement
%       iterations. It also scales the rounding threshold of e_M, the bound
%       and KKT tolerances of Step 1, the check of Z, the tie threshold of
%       clsp_cv_alpha and the verification tolerances of Step 2 (in the
%       terms of each row and the size of each variable;
%       tol_v = sqrt(tolerance)*s_u in the solution space). A finite
%       positive number (else an mclsp:input error).
%
%     'iteration_limit' : integer or [], default = [] (50)
%       Limit of the refinement loop (r > 1), which stops as soon as the
%       number of iterations exceeds it, and with bounds or slack_sign the
%       maximum number of active-set passes of the bounded Step 1 (in each
%       refinement iteration), after which the lsqlin fallback is used. A
%       positive whole number (else an mclsp:input error); values above
%       2^31 - 1 are stored as 2^31 - 1, i.e. no practical limit.
%
%     'final' : logical or [], default = [] (true)
%       If true, the convex program of Step 2 is solved: z minimizes a
%       weighted L1/L2 norm around zhat0 subject to A_k*z = w* and to the
%       bounds and slack signs. A feasible anchor is returned without a
%       solver; otherwise the solver solution is verified row by row,
%       retried, its variables that a row holds at a bound are set to it,
%       and it is polished (alpha = 1 on its active set; every alpha with a
%       diagonal Z exactly). On failure, z = zhat is returned with a
%       warning; a successful retry issues no warning and is recorded in
%       status.retry.
%
%     'alpha' : numeric or [], default = [] (1)
%       Regularization parameter (weight) of Step 2, a single value in
%       [0, 1]:
%       - alpha = 0: Lasso (L1 norm);
%       - alpha = 1: Tikhonov regularization or Ridge (L2 norm);
%       - 0 < alpha < 1: Elastic Net, whose effect depends on the units of
%         x (see Limitations).
%       With alpha = 1 (the default), the Step 2 solution is unique and,
%       for Z = I, the minimum-norm (bounded) least-squares solution. The
%       endpoints are exact (no rounding to 0 or 1), and alpha is not used
%       if final is false. A vector raises an mclsp:input error (the
%       selection by NRMSE was removed, since all alpha attain the same
%       residual; see clsp_cv_alpha), as do NaN, Inf, non-numeric and
%       out-of-range values.
%
%     'cond_tolerance' : numeric or [], default = [] (1e-14)
%       Relative singular-value cutoff of the condition numbers (kappaC,
%       kappaB, kappaA), a finite number in [0, 1) (else an mclsp:input
%       error); it does not affect the estimate and does not depend on
%       rcond. It is stored and reused by the diagnostic refits.
%
%     'bounds' : [], [lo hi] or an n x 2 matrix, default = []
%       Bounds on the variables x, enforced in Step 1 by bounded-variable
%       least squares on A_k and imposed as constraints in Step 2. One of:
%       - []: no bounds;
%       - [lo hi]: the same bounds for all x;
%       - an n x 2 matrix with one row [lo hi] per x variable, i.e. per
%         column shared by C and M.
%       -Inf (lo) or Inf (hi) denotes an unbounded side, and [-Inf Inf]
%       gives the same results as no bounds; lo <= hi is required, and
%       NaN, a complex endpoint ("bounds must be real, not complex."),
%       lo = Inf or hi = -Inf (no finite value) is rejected. The bounds
%       apply to x only (the slacks are restricted by slack_sign), require
%       a diagonal (0/1) Z and must admit 0 where Z_jj = 0.
%
%     'slack_sign' : logical or [], default = [] (false)
%       If true, the slack variables of the S block must be >= 0 (S_ii = +1
%       encodes <=, S_ii = -1 encodes >=), enforced in the same way as
%       bounds, with a diagonal (0/1) Z. The constraint rows remain
%       least-squares rows: an inequality row is free on its feasible side
%       and a least-squares row on its infeasible side. The residual slacks
%       (Q) are never constrained; without S columns, it has no effect.
%
%     'scale' : logical or [], default = [] (false)
%       If true, the columns of A*Z are equilibrated: both steps are solved
%       for A*Z*D with D = diag(1/||(A*Z)_j||_2) (1 for zero columns; the
%       column lengths are computed without overflow or underflow) in the
%       variables u = D^-1*z (with the bounds divided accordingly), and
%       z = D*u is returned. rcond, rank and sv_discarded then refer to the
%       singular values of A*Z*D, and the minimum-norm selection (zhat0,
%       Step 2 with alpha = 1) and the Step 2 norms are taken in u, so that
%       the estimate of an underdetermined problem can differ from the
%       unscaled one. Requires a diagonal (0/1) Z; the setting is stored
%       and used by the diagnostic refits.
%
%     'solver' : character row vector, string scalar or [], default = []
%       The solver of Step 2 (case-insensitive): 'quadprog' (every alpha),
%       'linprog' (alpha = 0) or 'dual newton' (alpha = 1, the exact dual
%       semismooth Newton method of mclspl2, which needs no toolbox). By
%       default, linprog for alpha = 0 (retried with quadprog) and quadprog
%       for alpha > 0 (retried with the dual Newton method at alpha = 1 and
%       with tolerances of 1e-8 for 0 < alpha < 1). A given solver disables
%       the retry with another solver (a given quadprog is still retried
%       with tolerances of 1e-8). quadprog and linprog (and the lsqlin
%       fallback of Step 1) require the Optimization Toolbox; without it,
%       use alpha = 1 (the dual Newton retry) or the toolbox-free mclspl2.
%       If Step 2 needs a solver, an unknown name warns and returns zhat.
%       An invalid type, a missing name, 'linprog' at alpha > 0 or
%       'dual newton' at alpha < 1 raises mclsp:input (the alpha checks
%       apply when final is true). The requested solver is stored in
%       solver_args and reused by the refits of clsp_corr, clsp_ttest and
%       clsp_cv_alpha.
%
%   Details
%
%   The problem is written as one linear system A*z = b with
%   A = [C S 0; M 0 Q], z = (x, y, y_res) and b = (b_C, b_M): the
%   constraint rows C (e.g. known totals or linear restrictions), the
%   model rows M (e.g. observations or known cells), the slacks y of the
%   constraint rows (an inequality is an equality with a slack variable)
%   and, for r > 1, the residual slacks y_res of the model rows.
%
%   All rows are least-squares rows. The rows of C are fitted in least
%   squares (soft), like the rows of M: in an inconsistent system, the fit
%   of the C rows is traded off against the fit of the M rows, although an
%   individual row may still be met exactly. Only bounds and the sign of
%   the S slacks (slack_sign) are enforced exactly; a signed slack does not
%   make its row a hard equality or inequality. A hard-constraint mode
%   (C*x + S*y = b_C imposed exactly) is not implemented.
%
%   Step 1. A_k is A*Z with the singular values sigma <= rcond*sigma_max
%   set to zero (one SVD, A_k = U_k*S_k*V_k'); it replaces A*Z throughout:
%   in the Step 1 estimate, in the bounded least-squares problem and its
%   KKT check, in the target w* and rho and in the Step 2 constraint. The
%   unbounded estimate is zhat0 = A_k^+*b.
%   - Bott-Duffin form. zhat0 equals (Z*A'*A*Z)^+*Z*A'*b with the cutoff
%     squared on its eigenvalues, but does not square the condition
%     number of A*Z.
%   - Exact zero rows. A row of A*Z whose coefficients are all exactly 0
%     is left out of A_k: with b_i ~= 0, it adds b_i^2 to rho^2 and to
%     residual^2; it does not count in the default cutoff (a zero row
%     appended to diag(1, 2.3e-8) discarded 2.3e-8 in rclsp 3.0.1).
%   - Iterative refinement. zhat0 and the least-squares solutions on the
%     free columns of the bounded Step 1 are refined once in the rows of
%     A_k: the residual of every row is solved again with the same
%     pseudoinverse, and the correction is kept if no row's residual grows
%     by more than its rounding, 10*eps*(n_i + 1)*(|A_k|*|z| + |b|)_i
%     (n_i: the nonzero coefficients of row i). The SVD mixes the rows at
%     the rounding level of the largest ones; the correction solves each
%     row in its own scale and keeps zhat0 the minimum-norm solution.
%   - Bounds. With bounds and/or slack_sign, zhat solves
%     min ||b - A_k*z||_2 subject to the bounds by bounded-variable least
%     squares (BVLS), the Lawson-Hanson active-set method in the bounded
%     form of Stark and Parker. From a feasible start, least-squares steps
%     on the free columns (expressed in the orthonormal basis U_k of the
%     range of A_k, with a machine-precision cutoff only) are taken up to
%     the first blocking bound, and the fixed variable with the largest
%     violation of the KKT conditions above the rounding level of its
%     gradient is released until none is left. Its iterates are always
%     feasible.
%   - KKT check. The gradient of column j is weighted by its length
%     relative to the longest column, g_j = a_j'*(A_k*z - b)/w_j,
%     w_j = ||a_j||_2 / max_k ||a_k||_2, so that a short column with a
%     small gradient that can still fit b is not overlooked. A fixed
%     variable is released if its violation exceeds f_j =
%     (|A_k|'*e)_j / w_j, the rounding level of g_j made up of the rounding
%     levels e_i of its own rows, and the result is verified by the full
%     KKT conditions of every variable within its own tolerance tol_j =
%     max(tolerance*(|A_k|'*(|A_k|*|z| + |b|))_j / w_j, f_j), so that a
%     small variable next to large ones is checked in its own scale and
%     rescaling C and b by a common factor does not change the estimate. A
%     repeated active set (a cycle) whose point passes this verification
%     ends with 'converged'; the largest violation is reported in
%     status.kkt_error.
%   - Bound tolerance. One per variable: tolerance times the size of z_j
%     in its smallest row, min_i (|A_k|*|z| + |b|)_i / |a_ij| (in u with
%     scale = true), at least the rounding level of its rows. A
%     least-squares step beyond a bound by more than this tolerance is
%     interpolated to the first blocking bound; within it, the step is
%     clipped, and a variable whose clipping changes a row of A_k*z by
%     more than its rounding level is fixed at the bound and the free
%     problem is solved again.
%   - Fallback. A cycle at a point that fails the verification,
%     iteration_limit passes or a failed verification switch, with a
%     warning, to a bounded least-squares fallback solved by lsqlin of the
%     Optimization Toolbox (interior-point, tolerances of 1e-12, at most
%     500 iterations; rclsp uses CVXR with CLARABEL and pyclsp scipy's
%     lsq_linear(..., method="bvls") here), whose solution is snapped to
%     the bounds within tolerance times the size of each variable,
%     re-solved exactly on its free set and verified in the same way. If
%     the fallback fails too (or lsqlin is not available), the last
%     feasible point is kept with a warning.
%   - Refinement. If r > 1 and the problem has model rows, Step 1 is
%     repeated with Q = diag(-sign(e_M)), e_M = b_M - M*x, whose entries
%     with |e_i| <= tolerance*(|b_M| + |M|*|x|)_i are set to zero. For
%     Z = I and nonzero residuals in all model rows, (x, y) then minimizes
%     ||x||^2 + ||y||^2 + ||b_M - M*x||^2 subject to C*x + S*y = b_C (if
%     these rows are consistent). nrmse and residual refer to the
%     augmented system; nrmse_partial and r2_partial still measure
%     b_M - M*x.
%
%   Step 2. If final is true, z minimizes (1 - alpha)*||z - zhat0||_1 +
%   alpha*||z - zhat0||_2^2 subject to A_k*z = w*, the bounds and the
%   slack signs, where w* = A_k*zhat is the fitted vector of Step 1
%   (unique: the projection of b onto {A_k*z : lb <= z <= ub}). The
%   program is always feasible (zhat satisfies it), strictly convex for
%   alpha > 0 and has the residual rho for every alpha, which only selects
%   among the equally well-fitting solutions. For Z = I and alpha = 1, z
%   is the minimum-norm (bounded) least-squares solution. Without active
%   bounds or slack_sign and with a diagonal Z, z = zhat for every alpha.
%   - rho and residual. rho = ||b - w*||_2 (rho) is the smallest residual
%     of the retained system A_k under the bounds (with the exact zero
%     rows of A*Z, w*_i = 0); residual is that of the returned z on the
%     original A. They agree up to solver accuracy unless singular values
%     were discarded. rho = 0 is feasibility within the numerical rank,
%     not exactness.
%   - Componentwise tolerances. Every tolerance of a row or a variable is
%     in its own terms: a row is held to (|A_k|*|z| + |w*|)_i plus its
%     floor fl_i = 10*eps*(|A_k|*sigma)_i, the rounding of its unknowns
%     (sigma_j: the size of z_j in its largest row,
%     max_i (|A_k|*|zhat| + |w*|)_i / |a_ij| over the coefficients above
%     sqrt(eps) of the largest of column j), plus
%     30*eps*(|U_k|*S_k*|V_k|'*|z|)_i if singular values were discarded;
%     a bound is held to the size of its own variable. Two normwise
%     checks, which can only reject a point, use s_u = ||zhat||_inf (else
%     ||zhat0||_inf, else 1; in u with scale = true): the error in the
%     units of z and the objective.
%   - Feasible anchor. If every component of the anchor zhat0 lies within
%     tolerance times its own size of its bounds (plus the rounding of
%     zhat0), the error of the clipped anchor in the units of z,
%     ||A_k^+*(A_k*z - w*)||_2, is <= tolerance*s_u and every row is met
%     within (tolerance + 30*eps) times its terms plus fl_i, the clipped
%     anchor is returned without a solver (status.solver = 'none (anchor
%     feasible)'). If the anchor is not feasible and the system has no
%     rows or no columns, the clipped anchor is the exact minimizer
%     ('none (no equality rows)').
%   - Solver. Otherwise, the program is solved by linprog (alpha = 0,
%     the dual simplex method) or quadprog (alpha > 0, interior-point-
%     convex, OptimalityTolerance = ConstraintTolerance = 1e-10,
%     MaxIterations = 1000), unless 'solver' is given. Retries: the
%     default quadprog at alpha = 1 with the dual Newton method; the
%     default linprog with quadprog; quadprog otherwise (0 < alpha < 1, or
%     given) with OptimalityTolerance = ConstraintTolerance = 1e-12,
%     StepTolerance = 1e-14 and 2000 iterations (the counterpart of
%     CLARABEL with static_regularization_constant = 1e-12 in rclsp and
%     pyclsp). A try is retried if it fails, returns 'optimal_inaccurate'
%     or fails verification; status.retry lists the reasons, separated by
%     "; ", and a verified 'optimal_inaccurate' solution of an earlier try
%     is kept if the retries fail. The exit flags are mapped to
%     'optimal' (1), 'optimal_inaccurate' (2), 'user_limit' (0),
%     'infeasible' (-2) and 'unbounded' (-3). Bounds that no minimizer can
%     reach (outside zhat0 +- (2r + tol_v), r = min(f(zhat)/(1 - alpha),
%     sqrt(f(zhat)/alpha)) for the objective value f(.)) are not passed to
%     the solver, since a loose bound (e.g. 1e12) degrades its accuracy.
%   - Scales. quadprog and linprog solve the program in the correction
%     y = (u - u_hat)/s_d from the bounded Step 1 fit u_hat (zhat in u),
%     which meets every row, with s_d = min(||u_hat - u_a||_inf, s_u)
%     (u_a: the anchor in u): each equality row is divided by its own
%     terms at u_hat (at least tolerance*(|A_k|*sigma)_i, at most s_d
%     times its largest coefficient), each bound of quadprog is a row of
%     A*x <= b multiplied by s_d/v_j, v_j = |u_hat_j| (at least
%     tolerance*s_u, at most s_d), and for 0 < alpha < 1 the objective is
%     divided by 1 - alpha + alpha*s_d. The absolute tolerances of the
%     solver then apply to every row and bound in its own scale. The L1
%     norm is linearized as |d| <= t. The dual Newton method solves
%     min ||u - u0||_2^2 subject to V_k'*u = V_k'*u_hat and the bounds
%     exactly, without a toolbox.
%   - Held variables. If a row's target w*_i lies within the rounding of
%     its terms (plus fl_i) of the smallest or largest value that the row
%     can take over the bounds (e.g. a zero total of cells >= 0), every
%     variable of the row must lie at the bound that attains it, and a
%     solver value within the bound tolerance of that variable is set to
%     the bound.
%   - Verification. The solver output must cross each bound by at most
%     sqrt(tolerance) times the size of its variable, max(|u_hat_j|, v_j);
%     after clipping to the bounds, every row must satisfy
%     |A_k*z - w*|_i <= sqrt(tolerance)*(|A_k|*|z| + |w*|)_i + fl_i
%     (after the polishes below), the error in the units of z,
%     ||A_k^+*(A_k*z - w*)||_2, must be <= tol_v = sqrt(tolerance)*s_u,
%     and the objective must not exceed that of zhat, which is feasible,
%     by more than sqrt(tolerance)*max(f(zhat), tolerance*(s_u + s_u^2)).
%     ||A_k*z - w*||_2 is not compared with a tolerance in the scale of
%     the largest rows, which does not see a small row missed by 100 %.
%   - Polish (alpha = 1). A verified solver solution is polished on its
%     active set: the variables within their bound tolerance of a bound
%     (then within the geometric mean of it and tolerance times their
%     size, then within the latter) are fixed at it, and the anchor is
%     projected exactly onto the rows on the free set. The polished point
%     is accepted only if every row is met in its own terms, the KKT sign
%     conditions hold (checked by a small linear program, solved by
%     linprog) and its objective does not exceed that of the solver
%     solution by more than the tolerance of the comparison with zhat; the
%     variables that it fixed in an unmet row are released and the point
%     is projected again (a point so reached must meet the rows and the
%     sign conditions at the rounding level), at most 21 active sets per
%     detection. If no polished point meets every row, the one closest to
%     the rows is kept if it is closer than the solver solution
%     (status.polish false).
%   - Exact polish. With a diagonal Z, a verified solver solution (for
%     alpha = 1, after the polish above) is replaced by the exact
%     minimizer of the Step 2 program, found by a primal active-set method
%     started from it, with the tolerances of each row, variable and
%     optimality condition (its linear programs are solved by linprog with
%     the dual simplex method). It is accepted if it meets every row in
%     its own terms (plus fl_i), its error in the units of z is <= tol_v
%     and its objective does not exceed that of the solver solution by
%     more than the same tolerance; otherwise the solver solution is kept
%     with status.polish false.
%   - Final check. The row and z-units checks are applied to the returned
%     z on every path (solver, polish and feasible anchor); on failure,
%     and after the retries if a solver solution misses a row, z = zhat,
%     which meets every row, is returned with a warning stating the
%     reason.
%
%   Connected blocks. If r = 1 (or there are no M rows) and Z is diagonal,
%   the connected blocks of A*Z (its rows and columns joined by its exact
%   nonzeros) are solved apart, Step 1 and Step 2 each at its own scales,
%   when the scales of two blocks (the largest term |b_i| + (|A|*|c|)_i of
%   their rows, c the point of the bounds nearest 0) differ by more than
%   1e6; otherwise the model is solved whole. The cutoff rcond*sigma_max
%   is that of the whole A*Z (rank adds up), so that the split changes the
%   computation, not the estimator. An unknown in no row takes its anchor
%   0 clipped to its bounds, and the statuses of the blocks are combined
%   (see status below). Supported range: in a connected block, the rows
%   are met to their own terms only while their scales
%   (|A|*|zhat| + |b|)_i differ by at most 1e12; beyond it, a warning says
%   that the small rows may be inaccurate (also when the status is
%   'optimal' and status.polish is true).
%
%   To ensure cross-platform reproducibility, all CLSP implementations use
%   a modified condition number function based on singular values, with a
%   relative cutoff equal to cond_tolerance times the largest singular
%   value; it does not depend on rcond.
%
%   Refits. In clsp_solve, the settings final, rcond, tolerance,
%   iteration_limit, Z, bounds, slack_sign and scale keep their stored
%   values when they are not given; alpha, cond_tolerance, r and solver
%   return to their defaults unless given. Without C, M and (m, p), the
%   stored specification (A_base, i.e. A without Q) is reused, with a new
%   b if given. The stored settings, alpha, r, cond_tolerance, the solver
%   (solver_args) and the fit specification (problem, C, S, M, m, p, i, j,
%   zero_diagonal, stored in spec) are reused by the refits of clsp_corr,
%   clsp_ttest(model, 'simulate', true) and clsp_cv_alpha.
%
%   Returns
%
%   MODEL, a struct whose fields have the names of the attributes of the
%   pyclsp class:
%     A, A_base - the canonical design matrix [C S 0; M 0 Q], where Q is
%       empty (r = 1) or diag(-sign(e_M)) (r > 1), and the same matrix
%       without Q, from which every refit starts
%     spec - the inputs of the fit specification (a struct): problem, C,
%       S, M, m, p, i, j, zero_diagonal
%     C_idx, S_idx - the size [rows columns] of the C block, and the
%       column range [first last] (1-based) of the S block in A (empty if
%       last < first)
%     b, Z - the right-hand side and the projector
%     rcond, tolerance, iteration_limit, final, alpha, bounds, slack_sign,
%       scale - the settings of the fit (bounds as supplied)
%     cond_tolerance - the relative cutoff of the condition numbers as
%       supplied ([] = the default), reused by the diagnostic refits
%     solver_args - the solver of the fit (a struct with the field solver,
%       upper-cased, e.g. 'QUADPROG'; struct() if none was given), reused
%       by the diagnostic refits at every alpha at which it applies
%     x_lb, x_ub - the lower and upper bounds on x (-Inf/Inf if unbounded)
%     zhat, zhat0 - the Step 1 estimate and the unbounded Step 1 estimate
%       A_k^+*b (for the final Q if r > 1), the anchor of Step 2
%     r, r_max - the number of refinement iterations performed and
%       requested
%     rank, sv_discarded - the effective rank of A*Z (the rank of A_k; of
%       a model split into blocks, the sum over the blocks) and the
%       discarded singular values (of A*Z*D with scale = true), padded with
%       zeros to min(m, n) - rank values (m x n the size of A*Z; empty if
%       rank = min(m, n), e.g. for a tall matrix of full column rank, also
%       with exact zero rows appended)
%     fixed, fixed_at - the final working set of Step 1, i.e. the
%       components of z that the active-set method (or, after a fallback,
%       lsqlin) fixed at a bound (a logical vector), and the pass of fixing
%       (0 = free); not the set of binding bounds: a free component can
%       also end at a bound
%     z, x, y - the final estimate (equal to zhat if Step 2 is disabled or
%       falls back), its variable part (an m x p matrix for AP, else a
%       column vector or the shape set by m and p) and its slack part (the
%       S slacks followed by the residual slacks of Q)
%     rho - ||b - w*||_2, the smallest residual of the retained system A_k
%       under the bounds (NaN if final is false; an exact zero row adds
%       b_i^2 to rho^2)
%     residual - ||b - A*z||_2 with the original A. Both norms (like
%       eq_error, the NRMSE, the partial R^2 and the sensitivity bands) are
%       computed without overflow or underflow: with C = [1; 0] and
%       b = [s; s], rho = residual = |s| also at s = 1e-170 and 1e155
%     status - a struct:
%       step1 - 'converged', 'bvls fallback' or 'not converged: <reason>'
%       rho - 'pinv', 'bvls' or 'skipped'
%       final - the solver status ('optimal' or 'optimal_inaccurate'),
%         'fallback: <reason>' or 'skipped'
%       solver - the solver that supplied the result (on fallback, the
%         last name attempted), 'none (anchor feasible)', 'none (no
%         equality rows)' or '' (skipped)
%       retry - the reasons of the Step 2 retries, separated by "; ", or ''
%       polish - whether the Step 2 solution was polished (on its active
%         set for alpha = 1, by the exact polish for every alpha with a
%         diagonal Z): true, false or [] if Step 2 is skipped
%       tol_v - the solution-space tolerance (NaN if skipped; the bounds
%         and the rows are verified in the size of each variable and the
%         terms of each row instead)
%       kkt_error - the KKT violation of Step 1, at most its componentwise
%         tolerance on convergence (without bounds, the unweighted
%         max|A_k'*(A_k*zhat0 - b)|)
%       scale, bound_error and eq_error (||A_k*z - w*||_2, NaN if skipped)
%     Of a model split into blocks, the statuses of the blocks are
%     combined: step1 is the first one other than 'converged', final the
%     first fallback (else 'optimal_inaccurate' if a block has it, else
%     'optimal'), solver the solvers that ran, joined by ", " (else the
%     first 'none (...)'), retry the retries joined by "; ", polish true
%     if every block that ran a solver was polished, tol_v and kkt_error
%     the largest; residual, bound_error and eq_error are those of the
%     whole model.
%     kappaC, kappaB, kappaA - the spectral condition numbers of the
%       constraint rows C_canon, of A*C_canon^+ and of A
%     nrmse, nrmse_partial, r2_partial - the NRMSE of the full system and
%       the NRMSE and R^2 of the M block (NaN without M rows)
%     z_lower, z_upper, x_lower, x_upper, y_lower, y_upper - heuristic
%       condition-weighted sensitivity bands
%       z -/+ |z|*kappa(A)*||b - A*z||_2 / ||b||_2 (no statistical coverage)
%     seed - the random seed of the diagnostics (123456789), with which
%       MATLAB's rng is seeded for every call
%     rmsa, rmsa_i, ..., rmsa_failures, nrmse_ttest, nrmse_ttest_failures,
%       cv_alpha_result - the results of the diagnostics, stored in the
%       model returned by clsp_corr, clsp_ttest and clsp_cv_alpha (cleared
%       by a fit)
%
%   Errors
%
%   An error with the identifier mclsp:input is raised for malformed or
%   inconsistent inputs: a problem that is not a string; a missing b;
%   neither C, M nor (m, p); for AP, a missing m or p, an m, p, i or j that
%   is not a positive whole number or an indivisible i or j; a missing C or
%   M for CMLS; non-conformable blocks; complex, non-numeric or non-finite
%   (NaN or Inf) entries in C, S, M, b or Z; r < 1; an invalid Z; invalid
%   bounds; bounds, slack_sign or scale with a non-diagonal Z; bounds
%   excluding 0 on a coordinate excluded by Z; an invalid alpha, rcond,
%   tolerance, iteration_limit, cond_tolerance, solver or flag; an unknown
%   option; a failed pseudoinverse ("Pseudoinverse estimate zhat failed.").
%   The messages are listed in the README (Errors and Warnings).
%
%   Warnings and troubleshooting
%
%   A warning has the identifier mclsp:warn, and the result is still
%   returned: the outcome is recorded in model.status, which is the
%   reliable way to check a fit programmatically. warning('off',
%   'mclsp:warn') silences the warnings, and warning('error',
%   'mclsp:warn') turns them into errors.
%   - "Bounded least-squares active set did not converge (<reason>);
%     using lsqlin BVLS". The active-set method of the bounded Step 1
%     cycled at a point that failed the KKT verification (cycle), reached
%     iteration_limit passes (iteration_limit) or its solution failed the
%     KKT verification (KKT error ..., ... times its componentwise
%     tolerance). lsqlin solved the same problem, and its solution passed
%     the same verification; status.step1 = 'bvls fallback'. Usually
%     nothing is to be done: the result is a verified bounded
%     least-squares solution. If it occurs often, check the scaling of the
%     columns ('scale', true, see Limitations) or, for iteration_limit,
%     increase 'iteration_limit'.
%   - "Bounded least-squares active set did not converge (<reason>;
%     lsqlin BVLS: <error>); the last feasible estimate is kept". Both
%     methods failed (or lsqlin is not available, e.g. without the
%     Optimization Toolbox). zhat is the last feasible point of the
%     active-set method: it satisfies the bounds but is not a verified
%     minimizer; status.step1 = 'not converged: <reason>', and
%     status.kkt_error gives its KKT violation. Step 2 is still run, but
%     its target w* is then not the bounded least-squares fit. Do not use
%     the estimate as a least-squares solution. Equilibrate the columns
%     with 'scale', true (or rescale the columns of C, S and M and the
%     bounds yourself), or discard near-null directions with a larger
%     'rcond'.
%   - "the rows of a connected block of A differ in scale by a factor of
%     <ratio> (> 1e+12): its small rows are met only to the rounding of
%     its large ones, and their fit may be inaccurate". In a connected
%     block of A_k, the row scales (|A|*|zhat| + |b|)_i differ by more
%     than the supported range, 1e12 (see Connected blocks): the SVD, the
%     least-squares solves and the solvers meet the small rows only to
%     about eps times the large ones. The result is still returned, also
%     as 'optimal' with status.polish true. Check the small rows of the
%     block (b - A*z). Measure the large and the small quantities in units
%     closer to each other, or model them as separate blocks (no unknown
%     in common), which are solved apart.
%   - "Step 2 failed (<reason>); falling back to zhat". Step 2 was not
%     accepted: the solver raised an error or is not available
%     (SolverError: ...), returned a status other than 'optimal' or
%     'optimal_inaccurate' (status ...) or its solution failed the
%     verification (verification failed: a bound is crossed by ... times
%     its tolerance; verification failed: ||A_k^+*(A_k*z - w*)||_2 = ... >
%     tol_v = ...; verification failed: a row of A_k*z = w* is unmet by
%     ... times its tolerance, for a row missed in its own terms, e.g. a
%     small row next to large ones; objective ... exceeds that of zhat,
%     ...; final verification failed: ... for the check of the returned
%     z). With the default solvers, this happens only after the retry.
%     z = zhat, status.final = 'fallback: <reason>', and residual is that
%     of zhat. The Step 1 estimate remains a (bounded) least-squares
%     solution; only the selection by alpha is lost. Try 'scale', true or
%     another solver ('solver', 'quadprog', 'linprog' for alpha = 0 or
%     'dual newton' for alpha = 1); for an unmet row, alpha = 1 (whose
%     polish usually meets every row). Without active bounds or signed
%     slacks and with a diagonal Z, Step 2 does not change zhat, and
%     'final', false skips it.
%   The messages of the toolbox solvers are not passed on: an
%   'optimal_inaccurate' solution is accepted only if it passes the
%   verification, and any other status leads to the retries or to the
%   fallback above. With sd(b) = 0, i.e. all entries of b (of b_M for R^2
%   and the partial NRMSE) exactly equal, clsp issues no warning: NRMSE is
%   Inf, R^2 is NaN, the p-values of clsp_ttest are NaN (with a warning)
%   and for r > 1 the iteration stops after the second iteration. The
%   warnings of the diagnostics are described in their help.
%
%   Limitations
%
%   - Soft constraint rows. The rows of C are least-squares rows like
%     those of M: in an inconsistent system, they are traded off against
%     the model rows, and individual rows need not be met exactly. A
%     hard-constraint mode is not implemented; exact restrictions are
%     available only as bounds on x (box and sign restrictions, lo = hi to
%     fix a value). A large row weight approximates a linear restriction
%     at the cost of a larger kappa(A), and r > 1 meets the constraint
%     rows exactly only under the conditions stated in Refinement, by
%     changing the estimator.
%   - Signed slacks are not hard inequalities. slack_sign = true restricts
%     the sign of the slacks of S, so that an inequality row is free on
%     its feasible side; on its infeasible side, it remains a
%     least-squares row.
%   - Step 2 needs active bounds. Without active bounds or slack_sign and
%     with a diagonal Z (in particular Z = I), Step 2 returns zhat for
%     every alpha (the feasible anchor, without a solver), for consistent
%     and inconsistent systems alike; alpha and clsp_cv_alpha then have no
%     effect.
%   - Numerical range. All steps use A_k, so rho, rank and the estimate
%     depend on the cutoff rcond: a discarded singular value is treated as
%     exactly zero, even if the full system has an exact solution, and rho
%     is the smallest residual only within the numerical range of A.
%     kappaA and the sensitivity bands are computed from A itself. The
%     default cutoff sqrt(max(size(A))*eps) grows with the number of rows
%     (exact zero rows do not count), so duplicating rows can discard a
%     direction near the cutoff: C = diag([1 2.5e-8]) with b = [1 1] gives
%     x = (1, 4e7), but the same rows stacked twice give (1, 0). Pass a
%     numeric rcond to compare fits of different sizes on the same
%     numerical range.
%   - Rows of very different scales. Blocks of A with no unknown in common
%     are solved apart when their scales differ by more than 1e6, but
%     within a connected block the rows are met to their own terms only
%     while their scales (|A|*|zhat| + |b|)_i differ by at most 1e12 (see
%     Connected blocks). Beyond that, a warning is issued, and small rows
%     (e.g. totals of 1 in a table with totals of 1e14) may be inaccurate
%     although the status is 'optimal' and status.polish is true. Within
%     the range, a variable whose own rows differ in scale by more than
%     about 1e5 can still stop short of its minimizer in Step 1 (see KKT
%     check), and the rounding of the large rows (about eps*max|b|) can
%     move such small cells by that amount between implementations.
%   - Ill-conditioning is reported, not removed. A singular value above
%     the cutoff is kept, and the estimate inherits its sensitivity: for
%     M = diag([1 1e-6]), changing b_2 from 1e-6 to 2e-6 changes x_2 from
%     1 to 2. 'rcond', 1e-5 discards that direction (x_2 = 0 in both
%     cases) at the cost of a larger residual. Step 2 selects among
%     solutions with the same fit and does not regularize this
%     sensitivity away; kappaA and the sensitivity bands show it.
%   - Which minimizer. With bounds, Step 1 returns a bounded least-squares
%     minimizer on A_k: its fitted vector is unique, but zhat itself is
%     unique only if the free columns have full column rank. The
%     minimum-norm (bounded) least-squares solution is obtained only by
%     Step 2 with alpha = 1 and Z = I (exact up to rounding if
%     status.polish is true or the anchor is feasible, within the
%     supported range of row scales, otherwise within the solver
%     accuracy); other alpha select by the L1/L2 distance to the unbounded
%     anchor zhat0, not by the norm of z. For alpha = 0, the Lasso
%     minimizer need not be unique, and the one returned depends on the
%     solver (linprog returns a vertex of the optimal set, CLARABEL in
%     rclsp and pyclsp an interior point; the exact polish keeps each in
%     its place).
%   - Units and r > 1. Multiplying C, S, M and b by a common factor leaves
%     the estimate unchanged for r = 1 without scale, and with
%     scale = true for alpha = 0 and alpha = 1, since the tolerances follow
%     the scale of the problem. Two cases depend on the factor:
%     - with scale = true and 0 < alpha < 1, by the definition of the
%       Elastic Net: the scaled displacement u - u_a changes with the
%       factor s, the L1 term by s and the squared L2 term by s^2, so that
%       their relative weight depends on the units (with
%       C = [3 2 2 -2; -3 3 -3 2], b = [2 -1], 0 <= x <= 2 and
%       alpha = 0.5, multiplying C and b by 0.01 moves x_1 from 0.3195 to
%       0.3956);
%     - with r > 1 and scale = false: the refinement block
%       Q = diag(-sign(e_M)) has entries +-1 in any units, so the
%       minimum-norm trade-off between x and the Q slacks depends on the
%       units of M and b (for C, M, b multiplied by 1e-9, x can change by
%       the order of x itself). With scale = true, the columns of Q are
%       equilibrated like the others, and the estimate does not depend on
%       a common factor.
%   - r > 1 and rounding. The signs of Q are taken from residuals that may
%     be rounding noise: a residual of a model row that is zero in exact
%     arithmetic and computed as e.g. 6e-33 in a row whose own terms are
%     of that order is not covered by the relative cutoff of Refinement
%     and takes a sign, so that its residual slack enters the next fit
%     and can change x by the order of x itself. The rule is that of
%     rclsp and pyclsp; different LAPACK and BLAS builds round
%     differently, so r > 1 results can differ between MATLAB releases or
%     platforms, as they can between implementations. Compare r > 1 fits
%     by nrmse_partial and the constraint rows, not by x, or use r = 1.
%   - Solver paths with nearly dependent columns. When the free columns of
%     A_k are nearly dependent (e.g. two almost equal columns), the
%     solvers can return a point within their tolerance that crosses a
%     bound by about 1e-9 and has a lower objective than the exact
%     minimizer of the Step 2 program, which is then kept with
%     status.polish false, or the exact minimizer; which one depends on
%     the solver path, so the result can differ between MATLAB releases,
%     platforms and implementations (rclsp itself returns either point
%     depending on the order of the rows).
%   - Units of x and 0 < alpha < 1. The Elastic Net weighs the L1
%     distance ||z - zhat0||_1, which grows linearly with the magnitude of
%     the values of x, against the squared L2 distance ||z - zhat0||_2^2,
%     which grows quadratically, so that a given alpha in (0, 1) acts
%     differently in different units of x (e.g. a table in thousands
%     instead of units of a currency): large numerical values favor
%     Ridge and small values favor Lasso. The endpoint objectives keep
%     their minimizers up to the change of units. With
%     C = [3 2 2 -2; -3 3 -3 2], b = [2 -1], 0 <= x <= 2 and
%     alpha = 0.5, x_1 = 0.3956 equals the Lasso estimate, but with b and
%     the bounds multiplied by 100 (x in a unit 100 times smaller),
%     x_1/100 = 0.3502, close to the Ridge estimate 0.3492. The candidates
%     between 0 and 1 of clsp_cv_alpha are therefore comparable only
%     within fixed units. Fix the units of the data before choosing alpha,
%     or use alpha = 0 or alpha = 1.
%   - Scaling. The tolerances are relative (to the terms of each row and
%     of each gradient component (|A_k|'*(|A_k|*|z| + |b|))_j, the size of
%     each unknown, the scale s_u of the unknowns and sigma_max), but by
%     default the columns are not scaled, and columns of very different
%     magnitude are hard for both steps: the bounded Step 1 may then fall
%     back or not converge, and Step 2 may fall back to zhat. With
%     'scale', true (or with columns rescaled to unit norm before the
%     fit), such failures are rare. The fallbacks keep a feasible Step 1
%     estimate and are reported (see Warnings and troubleshooting). If no
%     singular values are discarded, scaling does not change the (bounded)
%     least-squares fit, but it changes the minimum-norm selection of
%     underdetermined problems, which is then made in the scaled variables
%     (see scale).
%   - Heuristic diagnostics. The t-tests compare the observed NRMSE with
%     the mean of a resampled or simulated null sample (for the bootstrap,
%     close to the observed value by construction); the sensitivity bands
%     are condition-weighted heuristics without statistical coverage; the
%     RMSA and the correlogram describe the geometry of the constraint
%     rows and the effect of deleting them, not statistical significance.
%     The diagnostic refits that failed are counted but still included.
%   - Cross-validation assumptions. clsp_cv_alpha holds out random model
%     rows and never constraint rows: this assumes that random row splits
%     suit the application (blocked or forward folds for time-dependent
%     data are not provided), and constraint rows computed from the
%     observed b_M leak the held-out outcomes. Small differences between
%     the candidates need not translate into a better estimate.
%   - Dense linear algebra and problem size. All matrices are dense
%     MATLAB matrices (sparse inputs are converted), including the
%     projector Z of size (n + s) x (n + s), which is stored also when it
%     is the identity. Every fit computes an SVD of A*Z (in every
%     refinement iteration), checks the idempotency of Z by the dense
%     product Z*Z and passes dense matrices to quadprog and linprog, so
%     time and memory grow quickly with the number of unknowns; clsp_corr
%     (k refits), clsp_ttest(model, 'simulate', true) (sample_size refits)
%     and clsp_cv_alpha (numel(alphas)*folds refits) multiply the cost.
%
%   References
%
%   Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular
%   Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems.
%   Mathematics, 13(21), 3476. https://doi.org/10.3390/math13213476
%
%   Examples
%
%     % AP (TM), based on known row and column sums of X (3 x 3), X to be
%     % estimated: unbounded and x >= 0
%     b = [1 10 10 1 10 10];                 % row sums, column sums
%     model_u = clsp('problem', 'ap', 'm', 3, 'p', 3, 'b', b);
%     model_b = clsp('problem', 'ap', 'm', 3, 'p', 3, 'b', b, ...
%                    'bounds', [0 Inf]);
%     disp(round(model_u.x, 4)); disp(round(model_b.x, 4))
%     disp(find(model_b.fixed).'); disp(model_b.residual)
%
%     % CMLS (RP) with an inequality restriction beta_1 + beta_2 <= 1
%     % encoded in S: beta_1 + beta_2 + s = 1, where S_11 = +1 encodes <=
%     % if s >= 0
%     rng(1); D = [ones(50, 1), randn(50, 1)];
%     y = D * [0.8; 0.6] + 0.1 * randn(50, 1);   % beta_1 + beta_2 = 1.4
%     for sgn = [false true]
%         model = clsp('problem', 'cmls', 'C', [1 1], 'S', 1, 'M', D, ...
%                      'b', [1; y], 'slack_sign', sgn);
%         fprintf('slack_sign = %d: beta = %s, s = %.4f\n', sgn, ...
%                 mat2str(round(model.x.', 4)), model.y(1));
%     end
%
%     % AP (TM) with inconsistent totals (row sums 21, column sums 22) and
%     % x >= 0: every alpha attains the same residual rho
%     for a = [0 0.5 1]                      % Lasso, Elastic Net, Ridge
%         model = clsp('problem', 'ap', 'm', 3, 'p', 3, ...
%                      'b', [1 10 10 1 10 11], 'bounds', [0 Inf], ...
%                      'alpha', a);
%         fprintf('alpha = %g: %s, %s, rho = %.4f, residual = %.4f\n', ...
%                 a, model.status.final, model.status.solver, ...
%                 model.rho, model.residual);
%     end
%
%     % a diagonal Z excludes the 4th coefficient (Bott-Duffin inverse)
%     D = [1 0.3 -1.2 0.5; 1 -0.7 0.4 1.1; 1 1.5 0.2 -0.3; ...
%          1 -0.2 -0.9 0.8; 1 0.9 1.3 -1.4];
%     y = D * [1; 0.5; -0.5; 0] + [0.05; -0.02; 0.01; 0.03; -0.04];
%     model = clsp('M', D, 'b', y, 'Z', diag([1 1 1 0]));
%     disp(round(model.x.', 4)); disp(model.rank)
%
%     % the constraint row x_1 + x_2 = 1 conflicts with the model rows
%     % x_1 = 1, x_2 = 2: r > 1 moves the misfit of the model rows into
%     % the residual slacks
%     for r = [1 3]
%         model = clsp('C', [1 1], 'M', eye(2), 'b', [1 1 2], 'r', r);
%         fprintf('r = %d: x = %s, y_res = %s\n', r, ...
%                 mat2str(round(model.x.', 4)), ...
%                 mat2str(round(model.y.', 4)));
%     end
%
%     % two nearly collinear constraint rows: rcond discards the small
%     % direction
%     for rc = {[], 1e-4}
%         model = clsp('C', [1 1; 1 1 + 1e-6], 'b', [2 2.001], ...
%                      'rcond', rc{1});
%         fprintf('rank = %d, x = %s\n', model.rank, ...
%                 mat2str(round(model.x.', 4)));
%     end
%
%     % a small block next to a large one: the blocks are solved apart
%     model = clsp('C', eye(2), 'b', [1 1e15], 'bounds', [0 2; -Inf Inf]);
%     disp(model.z.'); disp(model.rho)
%
%   See also CLSP_SOLVE, CLSP_CORR, CLSP_TTEST, CLSP_CV_ALPHA,
%   CLSP_SUMMARY.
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
% an extra line to even the total number
