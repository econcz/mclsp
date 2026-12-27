# mclsp — Convex Least Squares Programming for MATLAB

[![View mclsp on File Exchange](https://www.mathworks.com/matlabcentral/images/matlab-file-exchange.svg)](https://www.mathworks.com/matlabcentral/fileexchange/185403-mclsp)

![mclsp: from a first estimate to the minimum](resources/mclsp.png)

**Convex Least Squares Programming (CLSP)** is a two-step estimator for solving underdetermined, ill-posed or structurally constrained least-squares problems. It combines pseudoinverse-based estimation with convex-programming correction (Lasso, Ridge or Elastic Net).

The cutoff on small singular values (`'rcond'`), the condition-number diagnostics and the verification of the correction make ill-conditioning visible and controllable; they do not remove the sensitivity of an ill-conditioned problem itself (see [Limitations](#limitations)).

All rows of the system, the constraint rows included, are fitted in least squares; only bounds on the unknowns and the signs of the slack variables are enforced exactly (see [How CLSP Works](#how-clsp-works) and [Limitations](#limitations)). The package also provides numerical stability analysis and CLSP-specific diagnostics, including partial R², normalized RMSE (NRMSE), Monte Carlo t-tests for mean NRMSE and heuristic condition-number-based sensitivity bands. All calculations use double precision.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Version 1.1.4 of mclsp implements the methodology of [pyclsp 5.1.0](https://github.com/econcz/pyclsp) and [rclsp 3.1.0](https://cran.r-project.org/package=rclsp) for every α in [0, 1]. Each row or variable has a tolerance in its own terms with a floor set by rounding. Step 2 verifies the solution and attempts to polish it to the exact minimizer. Blocks of `A` with no unknown in common are solved apart when their scales differ.

Step 2 is solved by the **Optimization Toolbox** (`quadprog`, `linprog`, `lsqlin`), like Stata's `clsp`; the toolbox-free version at α = 1 is [mclspl2](https://github.com/econcz/mclspl2), like Stata's `clspl2`. The [MATLAB-specific differences](#matlab-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How CLSP Works](#how-clsp-works): [Problem Types](#problem-types), [The Canonical Form](#the-canonical-form), [Notation](#notation), [Step 1](#step-1-pseudoinverse-estimate), [Step 2](#step-2-convex-correction), [Connected Blocks and Row Scales](#connected-blocks-and-row-scales), [Choosing α by Cross-Validation](#choosing-α-by-cross-validation), [Diagnostics](#diagnostics)
- [Examples](#examples):
  [1. CMLS (RP)](#1-quick-example-cmls-rp),
  [2. Non-Negativity Bounds](#2-ap-tm-with-non-negativity-bounds),
  [3. Inequality Constraints](#3-inequality-constraints-via-s-and-slack_sign),
  [4. Step 2](#4-step-2-α-ρ-residual-and-status),
  [5. Diagnostics](#5-diagnostics-clsp_summary-clsp_corr-clsp_ttest),
  [6. Cross-Validation](#6-choosing-α-by-cross-validation-clsp_cv_alpha),
  [7. Subspace Restriction](#7-subspace-restriction-with-z),
  [8. Residual-Sign Refinement](#8-residual-sign-refinement-r--1),
  [9. Truncation](#9-truncation-of-small-singular-values-rcond),
  [10. Grouped Totals and a Zero Diagonal](#10-ap-tm-with-grouped-totals-and-a-zero-diagonal),
  [11. Reading the Results](#11-reading-the-results),
  [12. Column Scaling](#12-column-scaling-scale)
- [User Reference](#user-reference): [`clsp` and `clsp_solve`](#estimator-clsp-and-clsp_solve), [the model struct](#the-model-struct), [`clsp_corr`](#correlogram-clsp_corr), [`clsp_ttest`](#t-test-clsp_ttest), [`clsp_cv_alpha`](#cross-validation-clsp_cv_alpha), [`clsp_summary`](#summary-clsp_summary), [errors and warnings](#errors-and-warnings-mclspinput-mclspwarn)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [MATLAB-Specific Differences](#matlab-specific-differences)
- [Tests and Parity](#tests-and-parity)
- [What's New in 1.1.4](#whats-new-in-114)
- [Citing](#citing)
- [Acknowledgments](#acknowledgments) · [Bibliography](#bibliography) · [License](#license)

## Installation

In MATLAB, install mclsp from [File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/185403-mclsp) (Add-Ons › Get Add-Ons) or by opening `mclsp.mltbx` from the [latest release](https://github.com/econcz/mclsp/releases/latest). The conda channel ilyabolotov has the package `matlab-mclsp` (`conda install -c ilyabolotov matlab-mclsp`).

To use a copy of the source instead, add the folder to the path:

```matlab
addpath('path/to/mclsp')
```

mclsp is written for MATLAB R2016b or later; it was tested on MATLAB R2026b (with the Optimization Toolbox) and R2025b (without it) and on GNU Octave 11.3, not on R2016b itself. A Step 2 fit that needs a solver at α < 1 requires the Optimization Toolbox; without it the fit warns and returns zhat. Feasible anchors need no solver. At α = 1 the dual Newton retry and a dense simplex method for the polishes are available without the toolbox; see also [mclspl2](https://github.com/econcz/mclspl2).

## How CLSP Works

### In Plain Terms

CLSP writes an estimation problem as one linear system `A`z = `b` and solves it in two steps. The rows of `A` are of two kinds:

- *constraint rows* (`C`), e.g. known totals or linear restrictions on the unknowns x;
- *model rows* (`M`), e.g. the observations of a regression or the known cells of a table.

An inequality is written as an equality with a slack variable (`S`). The system is usually underdetermined (more unknowns than independent equations), inconsistent (no exact solution) or both.

1. **Step 1** finds the best least-squares fit: the minimum-norm pseudoinverse solution (restricted to a subspace `Z` if one is given), or, with `bounds` on x, a bounded least-squares solution (bounded-variable least squares, BVLS, an active-set method that moves variables to and from their bounds).
2. **Step 2** (optional) keeps this fit and selects, among all solutions that attain it, the one closest to the unbounded pseudoinverse estimate `zhat0` in a Lasso (L1), Ridge (L2) or Elastic Net sense, subject to the bounds. `zhat0` is the Step 1 solution before bounds and slack signs are enforced, not the bounded Step 1 fit; without bounds and signed slacks, the two coincide.

The package then reports condition numbers, goodness-of-fit statistics, a row-deletion correlogram of the constraint rows, t-tests on the NRMSE, heuristic sensitivity bands and a cross-validation of α over the model rows.

Three properties matter most in practice:

- **All rows are least-squares rows**, the constraint rows `C` included. In an inconsistent system, the fit of the `C` rows is traded off against the fit of the `M` rows. Only `bounds` on x and the sign of the `S` slacks (`'slack_sign'`) are enforced exactly; a signed slack does not make its row a hard equality or inequality ([Example 3](#3-inequality-constraints-via-s-and-slack_sign)). A hard-constraint mode (`C`x + `S`y = `b`_C imposed exactly) is not implemented; an individual row is met exactly only if the fit allows it.
- **Both steps work with the numerical range of `A`**: singular values below a relative cutoff (`'rcond'`) are treated as zero. ρ measures the fit of this *retained* system; `residual` measures the fit of the returned estimate on the *original* `A` ([Step 2](#step-2-convex-correction)).
- **Ill-conditioning is made visible, not removed.** The cutoff `'rcond'`, the condition numbers and the verification of Step 2 make it visible and controllable; the sensitivity of an ill-conditioned problem itself remains ([Limitations](#limitations)).

### Problem Types

The option `'problem'` of `clsp` selects how `A` is built. The type is recognized by a substring of the lower-cased string (*'ap'*, *'tm'*, *'cmls'* or *'rp'* anywhere in it, so that e.g. *'tmp'* also selects AP).

| `'problem'` | How `A` and `b` are built | Examples |
|---|---|---|
| `''` (default): general problem | `A` = [`C` `S` 0; `M` 0 `Q`] from the supplied blocks, at least one of `C` and `M`; a missing block is a zero block of conformable size (no `S`: no slack columns; no `C`: no constraint rows). `b` is `b`_C followed by `b`_M. | 7–9 |
| `'ap'` or `'tm'`: allocation and tabular-matrix problems, AP (TM) | The unknowns are the cells of X ∈ ℝ^{m×p}, stored row by row in x and returned as an `m` × `p` matrix. The constraint rows are built from `m`, `p`, `i` and `j`: `m`/`i` row-sum rows (each covering `i` consecutive rows of X) and `p`/`j` column-sum rows (each covering `j` consecutive columns), and `b` starts with these totals. A supplied `C` (with `m`·`p` columns) is appended below them; `M` holds the model rows, e.g. the selection of known cells. | 2, 4, 6, 10 |
| `'cmls'` or `'rp'`: regression-type problems, CMLS (RP) | As for a general problem, but both `C` and `M` are required, e.g. `M` = a regression design matrix with `b`_M = y and `C` = linear restrictions on the coefficients. | 1, 3, 5, 11 |

`'zero_diagonal', true` (AP (TM) only) adds the min(`m`, `p`) model rows x_kk = 0 and appends the zeros to `b`. These rows are least-squares rows like all others; an exact zero requires `bounds` with lo = hi = 0 ([Example 10](#10-ap-tm-with-grouped-totals-and-a-zero-diagonal)).

For related problem classes, see the author's companion packages [mtmpinv](https://github.com/econcz/mtmpinv) (tabular matrix problems) and [mlppinv](https://github.com/econcz/mlppinv) (linear programming via regularized least squares), which are documented separately.

### The Canonical Form

```text
A z = b,      A = [ C  S  0 ]      z = [ x     ]      b = [ b_C ]
                  [ M  0  Q ]          [ y     ]          [ b_M ]
                                       [ y_res ]
```

- x ∈ ℝⁿ are the unknowns of interest, returned as `model.x` (for AP (TM), the m × p matrix X stored row by row, n = m·p).
- `C` (k × n) are the constraint rows with right-hand side `b`_C. For AP (TM), the row- and column-sum rows are built from `m`, `p`, `i` and `j`, and a supplied `C` is appended below them.
- `S` (k × s) holds the coefficients of the slacks y of the constraint rows, e.g. S_ii = +1 for a "≤" row and S_ii = −1 for a "≥" row. It restricts the fit only if the slacks are signed (`'slack_sign', true`).
- `M` (l × n) are the model rows with right-hand side `b`_M, e.g. a regression design matrix or the selection of known cells.
- `Q` (l × l) holds the coefficients of the residual slacks y_res. It is empty (no columns) unless `r` > 1 and is rebuilt by every fit ([Residual-Sign Refinement](#residual-sign-refinement-r--1)).
- `Z` is a symmetric idempotent matrix (a projector) on the space of z. With `Z` = I (the default), Step 1 uses the Moore–Penrose inverse; otherwise, the Bott–Duffin inverse restricts the estimate to the range of `Z`.

The slacks (y, y_res) are returned together as `model.y`; `model.S_idx` gives the column range of y in `A`.

### Notation

| Symbol | Meaning | In the package (`model = clsp(...)`) |
|---|---|---|
| `A` | canonical design matrix [`C` `S` 0; `M` 0 `Q`] | `model.A`; `model.A_base` without `Q` |
| `b` = (`b`_C, `b`_M) | right-hand side: constraint rows, then model rows | `model.b` |
| `C` | constraint rows, k × n | `model.A(1:k, 1:n)`, `model.C_idx` = [k n] |
| `S` | coefficients of the slacks y of the constraint rows, k × s | columns `model.S_idx(1):model.S_idx(2)` of `A` (none if the second index is smaller) |
| `M` | model rows, l × n | `model.A((k + 1):(k + l), 1:n)` |
| `Q` | coefficients of the residual slacks y_res, l × l (only for `r` > 1) | last l columns of `model.A` |
| `Z` | projector on the space of z (`Z` = I: Moore–Penrose; otherwise Bott–Duffin) | `model.Z` |
| z = (x, y, y_res) | all unknowns: x (n), the slacks y (s) and the residual slacks y_res | `model.z`; `model.x`; `model.y` = (y, y_res) |
| `A`_k | `A`·`Z` with the singular values σ ≤ `rcond`·σ_max set to zero (SVD `A`·`Z` = UΣVᵀ; U_k, Σ_k, V_k are the retained parts); `A`·`Z`·D with `'scale', true` | `model.rank`, `model.sv_discarded` |
| zhat0 | unbounded Step 1 estimate `A`_k⁺`b` (D·`A`_k⁺`b` with `'scale', true`), the anchor of Step 2 | `model.zhat0` |
| zhat | Step 1 estimate: zhat0 without bounds, otherwise the BVLS solution on `A`_k | `model.zhat` |
| w* | fitted vector `A`_k·zhat, the target of Step 2 (`A`_k z = w*) | not stored; see `model.rho` and `model.status.eq_error` |
| ρ | ‖`b` − w*‖₂, the smallest residual norm of the retained system `A`_k under the bounds | `model.rho` |
| α | weight of the Step 2 objective (0: Lasso, 1: Ridge, in between: Elastic Net) | `model.alpha` |
| m, p | dimensions of X in AP (TM) problems (n = m·p) | `model.x` is `m` × `p` |
| k | number of constraint rows (for AP (TM), the built totals plus the rows of a supplied `C`); the subscript k of `A`_k, U_k, Σ_k, V_k refers to the retained singular values, not to this number | `model.C_idx(1)` |
| n, s, l | numbers of unknowns x, of slacks y and of model rows | `model.C_idx(2)`, `model.S_idx`, `size(model.A, 1)` − k |

### Step 1: Pseudoinverse Estimate

```text
A_k   = U_k Σ_k V_kᵀ   (SVD of A·Z, the σ ≤ rcond·σ_max set to zero)
zhat0 = A_k⁺ b
```

For `Z` = I, zhat0 is the minimum-norm least-squares solution of `A`_k z = `b`, which is that of `A`z = `b` when no singular value is discarded. One numerical-rank policy holds throughout: `A`_k (computed from one SVD) replaces `A`·`Z` in the Step 1 estimate, in the bounded least-squares problem (including its reduced free-column problems) and its KKT check, in the target w* and ρ and in the Step 2 constraint. No second `rcond`-type cutoff is applied, so a direction kept in `A`_k is kept in every reduced problem of the bounded Step 1: these reduced least-squares problems use only a machine-precision cutoff (below), and the condition numbers use `cond_tolerance` ([Diagnostics](#diagnostics)).

**Exact zero rows.** A row of `A`·`Z` whose coefficients are all exactly 0 is left out of `A`_k: with b_i = 0 it changes nothing, and with b_i ≠ 0 (an inconsistent zero row) it only adds b_i² to ρ² and to `residual`² (its w*_i is 0). It does not count in the default cutoff (in rclsp 3.0.1, a zero row appended to diag(1, 2.3·10⁻⁸) discarded 2.3·10⁻⁸, and x₂ = 4.3·10⁷ became 0), and `model.sv_discarded`, which holds min(m, n) − `rank` values (m × n the size of `A`·`Z`), shows a zero for it only while the rows kept are fewer than the columns: a zero row appended to a tall matrix of full column rank leaves it empty.

**Iterative refinement.** zhat0 = V_kΣ_k⁻¹U_kᵀ`b` and the least-squares solutions of Step 1 on the free columns (see below) are refined once: the residual of every row of `A`_k is solved again with the same pseudoinverse, and the correction is kept if no row's residual grows by more than its rounding, 10·eps·(n_i + 1)·(|`A`_k|·|z| + |`b`|)_i (n_i: the nonzero coefficients of row i). The SVD and the basis U_k mix the rows at the rounding level of the largest ones, so that the accuracy of a small row next to large ones depended on the BLAS (with OpenBLAS, pyclsp 5.0.1 met the rows x₁ + 2x₂ + x₃ + x₄ = 23 and 2(x₂ + x₃ + x₄) = 23 next to a row of 8.2·10¹⁴ only to x₁ = 7.44 instead of 7.5). The correction solves the residual of each row in its own scale, with any BLAS. It lies in the range of the pseudoinverse, so that zhat0 stays the minimum-norm solution.

- **Cutoff.** The default (`'rcond', false`) is sqrt(max(m, n)·eps), with m the rows of `A` that are not exactly zero and n its columns. It reproduces the effective cutoff of the normal-equations form, is robust to the structural rank deficiency of AP (TM) problems and grows with the number of rows ([Limitations](#limitations)). `'rcond', true` uses `tolerance`; a number is used as given. The effective rank is reported in `model.rank` and the discarded singular values in `model.sv_discarded` (empty if none).
- **A discarded singular value is an exact zero.** With `A` = diag(1, 10⁻⁹) and `b` = (1, 2), the default cutoff gives x = (1, 0) and ρ = 2, although (1, 2·10⁹) fits `b` exactly ([Example 9](#9-truncation-of-small-singular-values-rcond) shows a truncation by `'rcond'`).
- **Bounds.** If `bounds` with a finite side are set or `'slack_sign', true` (with `S` columns), Step 1 solves the bounded problem below. Unbounded variables (`'bounds', [-Inf Inf]`) are the same problem as no bounds and give identical results.

zhat0 equals the Bott–Duffin form (`Z`·`A`ᵀ`A`·`Z`)⁺`Z`·`A`ᵀ`b` with the cutoff squared on its eigenvalues (a cutoff τ on the singular values of `A`·`Z` is τ² on the eigenvalues of the Gram matrix `Z`·`A`ᵀ`A`·`Z`), but does not square the condition number of `A`·`Z`. The same numeric cutoff on the eigenvalues would discard more: for `A` = diag(1, 10⁻⁵), `b` = (1, 1) and τ = 10⁻⁸, the SVD gives (1, 10⁵), whereas 10⁻⁸ on the eigenvalues gives (1, 0).

#### Bounds and Signed Slacks (Bounded-Variable Least Squares)

```text
min ‖b − A_k z‖₂   subject to   lb ≤ z ≤ ub
                  (z restricted to the coordinates admitted by Z)
```

The problem is solved by bounded-variable least squares, the Lawson–Hanson active-set method in the bounded form of Stark and Parker. Its iterates are always feasible, and a bound-violating estimate is never returned.

- **Outcome.** `model.status.step1` is *'converged'*, *'bvls fallback'* (the `lsqlin` fallback below, with a warning) or *'not converged: \<reason\>'* (the last feasible point is kept, with a warning). On convergence (*'converged'* or *'bvls fallback'*), zhat satisfies the KKT conditions of the bounded problem on `A`_k for every variable within its own tolerance tol_j (see below), i.e. it is a minimizer up to these tolerances.
- **Uniqueness.** The fitted vector `A`_k·zhat is unique; zhat itself is unique only if the free columns have full column rank (the pseudoinverse then takes the minimum-norm free part).
- **Working set.** `model.fixed` (a logical vector over z) reports the final working set, i.e. the variables the method fixed at a bound, and `model.fixed_at` the pass at which each was fixed (0 = free). It is not the set of binding bounds: with `C` = I₂, `b` = (2, 1) and bounds (0, 2), x = (2, 1) with no variable fixed. Count binding bounds from x and the bounds with an explicit tolerance.
- **Requirements.** Bounds require a diagonal (0/1) `Z`, and the coordinates excluded by `Z` (Z_jj = 0) must admit 0.

The algorithm in detail:

1. **Start** from a feasible point. A variable with an infinite side, or with 0 strictly inside its bounds (lb < 0 < ub), is free at the point of [lb, ub] nearest to 0; any other variable is fixed at the bound nearest to 0. A variable with lo = hi is fixed throughout.
2. **Solve** the least-squares problem on the free columns F, with the fixed values v moved to the right-hand side: z_F = (U_kᵀ`A`_k,F)⁺ U_kᵀ(`b` − `A`_k,B v). The columns are expressed in the orthonormal basis U_k of the range of `A`_k, which is exact (`A`_k = U_k Σ_k V_kᵀ) and keeps rounding noise outside that range out of the reduced problem; z_F is refined once in the rows of `A`_k (see *Iterative refinement* above). If z_F lies within the bounds up to tol_b, it is accepted after clipping, except that a variable whose clipping changes a row of `A`_k z by more than its rounding level, |a_ij|·|z_j − bound| > e_i(z) for a row i, is fixed at that bound and the free problem is solved again; otherwise, the method steps toward z_F up to the first blocking bound, fixes the blocking variables and repeats 2.
3. **Check** the KKT conditions with the column-weighted gradient g_j = a_jᵀ(`A`_k z − `b`) / w_j, where a_j is column j of `A`_k and w_j = ‖a_j‖₂ / max_k ‖a_k‖₂ (w_j = 1 for a zero column). A variable at its lower bound with g_j < −f_j, or at its upper bound with g_j > f_j, could improve the fit by moving into the interior: the one with the largest violation is released, and the method returns to 2; f_j = (|`A`_k|ᵀe(z))_j / w_j is the rounding level of g_j, made up of the rounding levels e_i(z) of its own rows, so that a small variable next to large ones is released in its own scale.
4. **Verify** the full KKT conditions: |g_j| ≤ tol_j for the free variables, g_j ≥ −tol_j at a lower and g_j ≤ tol_j at an upper bound. The largest violation is reported in `model.status.kkt_error` (without bounds, the unweighted max_j |a_jᵀ(`A`_k zhat0 − `b`)|; in u = D⁻¹z with `'scale', true`).

Each pass of 2 and 3 counts against `iteration_limit`. Details of the steps:

- **Reduced pseudoinverse.** The pseudoinverse of step 2 uses only a machine-precision cutoff, max(size)·eps relative to the largest singular value of U_kᵀ`A`_k,F itself, not to σ_max of `A`: with `A` = [[1, 10⁻⁸], [0, 0]], `b` = (1, 0) and x₁ fixed at 0 (`'bounds', [0 0; 0 Inf]`), the remaining column (singular value 10⁻⁸) belongs to the retained direction, and x₂ = 10⁸ fits `b` exactly.
- **Column weights.** The weight w_j makes the check of step 3 independent of the units of a single column: with `C` = [1, −10⁻⁹], `b` = −1 and 0 ≤ x ≤ 10¹², the raw gradient of x₂ at (0, 0) is only 10⁻⁹, yet x₂ = 10⁹ fits `b` exactly.
- **Rounding levels.** e_i(z) = 10·eps·((n_i + 1)·(|`A`_k|·|z| + |`b`|)_i + (|`A`_k|·σ(z))_i), plus 30·eps·(|U_k|·Σ_k·|V_k|ᵀ·|z|)_i if singular values were discarded, is the rounding level of row i (n_i: the coefficients of row i above the rounding noise; σ_j(z): the size of z_j in its largest row, as in [Solvers and Verification](#solvers-and-verification), at z). A cell of a zero total, whose own rows have terms 0, is 0 only to the rounding of its other rows, which the term (|`A`_k|·σ(z))_i allows for.
- **Release threshold.** A normwise rounding level, 10·eps·‖a_j‖₂·(‖|`A`_k|·|z|‖₂ + ‖`b`‖₂) / w_j, is ≈ 4.4 for x = 1, y = 10¹⁵ with 0 ≤ x ≤ 2, which exceeded the violation 1 of x at its bound 0: rclsp 3.0.1 returned zhat = (0, 10¹⁵) with ρ = 1 instead of 0.
- **Clipping.** A clipped variable left free would leave the others off their optimum: with the rows x₁ = −1, x₂ = 1, x₁ + x₂ = 0, x₃ = 10⁸ and x ≥ 0, rclsp 3.0.1 returned x₂ = 1 and ρ = 1.414 instead of 0.5 and ρ = 1.225, *'converged'*.
- **Fallback.** A repeated free set (a cycle) ends with *'converged'* if the point passes the verification of 4; otherwise a cycle, `iteration_limit` passes or a failed verification lead to a bounded least-squares fallback with a warning: `lsqlin` of the Optimization Toolbox (*interior-point*, tolerances of 10⁻¹², at most 500 iterations) solves the same problem (`A`_k, bounds), components within `tolerance` times their own size of a bound are set to the bound, and the free components are re-solved exactly by a pseudoinverse. The result is verified in the same way (rclsp uses CVXR with CLARABEL and pyclsp scipy's `lsq_linear(..., method="bvls", tol=1e-15)` here, see [MATLAB-Specific Differences](#matlab-specific-differences)). If that fails too (or `lsqlin` is not available), the last feasible point is kept with a warning.

The two tolerances follow the scale of the problem, componentwise:

- **Bound tolerance**, one per variable: tol_b,j = `tolerance`·min_i (|`A`_k|·|z| + |`b`|)_i / |a_ij| at the least-squares step (a_ij ≠ 0), i.e. `tolerance` times the size of z_j in its smallest row (0 for a variable in no row; with `'scale', true`, in u = D⁻¹z), at least the rounding level of its rows, min_i e_i(z) / |a_ij|. One tolerance for every variable (rclsp 3.0.1 and mclsp before this release: `tolerance`·max|`b`| / max|`A`·`Z`|) accepted a least-squares step that crossed the bound of a cell of 1 next to a cell of 10¹⁵ by up to 1.5·10⁷, and clipped it there. It has no floor of 1, so the bounded first step does not depend on the units of the data. The Elastic Net of Step 2 still depends on the units for 0 < α < 1 ([Step 2](#step-2-convex-correction)).
- **KKT tolerances**, one per variable: tol_j = max(`tolerance`·(|`A`_k|ᵀ(|`A`_k|·|z| + |`b`|))_j / w_j, f_j), i.e. relative to the magnitude of the terms of g_j, with the rounding level f_j as a floor. A single tolerance in the scale of the largest gradient (tol_g = `tolerance`·min(max(1, ‖`A`_kᵀ`b`‖_∞), ‖`A`_k‖_F·‖`b`‖₂)) hid the violation of a small variable next to large ones: with row totals, column totals and a known diagonal all equal to (10⁸, 1, 1, 1) and bounds (0, 2·10⁸), which exclude no feasible table, the three unit cells were returned as 0 (violation 3 < 4.47, ρ = 3 instead of 0), with *'converged'* and *'optimal'*, and `C` = I₂, `b` = (10⁸, 1) with bounds (0, 2·10⁸) gave zhat = (10⁸, 0). Rescaling `C` and `b` by a common factor does not change the result. The tolerances are per variable, not per row: if the rows of one variable differ in scale by more than about 10⁵, the residual of its small rows can stay below the tolerance of g_j, and Step 1 can stop short of the minimizer without a warning. Blocks of rows with no variable in common are solved apart when their scales differ ([Connected Blocks](#connected-blocks-and-row-scales)); within a block, rows whose scales differ by more than 10¹² are reported with a warning.

#### Residual-Sign Refinement (r > 1)

If `r` > 1 and the problem has model rows, Step 1 is repeated with

```text
Q = diag(−sign(e_M)),   e_M = b_M − M x,
```

which moves the misfit of the model rows into the residual slacks y_res.

- **When it acts.** Only if e_M ≠ 0, i.e. when the model rows cannot be fitted exactly together with the constraint rows; in a consistent system, the estimate equals that of `r` = 1. The signs of the residual slacks do not affect x, because y_res is unrestricted.
- **What it changes.** For `Z` = I and nonzero residuals in all model rows, (x, y) minimizes ‖x‖² + ‖y‖² + ‖`b`_M − `M`x‖² subject to `C`x + `S`y = `b`_C (if these rows are consistent): the constraint rows are then met exactly, and x is a Ridge-type compromise rather than the least-squares fit of `M` ([Example 8](#8-residual-sign-refinement-r--1)).
- **What the statistics refer to.** `nrmse` and `residual` refer to the augmented system and may be close to 0; `nrmse_partial` and `r2_partial` still measure `b`_M − `M`x.
- **Stopping.** Entries of e_M with |e_i| ≤ `tolerance`·(|`b`_M| + |`M`|·|x|)_i, in the terms of their own row, count as exact zeros (before: `tolerance`·max(‖`b`‖₂, ‖`M`x‖₂), which zeroed the misfit of a small row next to large ones), so rounding noise does not trigger the iteration. A residual that is zero in exact arithmetic but computed as rounding noise in a row whose terms are of that order still takes a sign ([Limitations](#limitations)). The iteration stops when the NRMSE changes by less than `tolerance` (or is *Inf* twice in a row, i.e. sd(`b`) = 0), after `r` iterations or once the iterations exceed `iteration_limit` (at most `iteration_limit` + 1); `model.r` reports the iterations performed and `model.r_max` the requested number.
- **Reproducibility.** `Q` is appended anew by every fit to `A` without `Q` (the stored specification `model.A_base`), so a fit with `r` = 1 after one with `r` = 3 equals a fresh fit with `r` = 1.

### Step 2: Convex Correction

If `'final', true` (the default), Step 2 computes

```text
w*  = A_k zhat,   zhat ∈ argmin ‖b − A_k z‖₂  s.t.  lb ≤ z ≤ ub   (Step 1)
ρ   = ‖b − w*‖₂
z*  = argmin (1 − α)‖z − z_a‖₁ + α‖z − z_a‖₂²
      subject to   A_k z = w*,   lb ≤ z ≤ ub
```

with the anchor z_a = `model.zhat0` (which equals `model.zhat` without bounds). w* is unique: it is the projection of `b` onto the convex set {`A`_k z : lb ≤ z ≤ ub}, equal to `A`_k`A`_k⁺`b` without bounds. Step 2 thus "corrects only the correctable deviance": in a consistent, unbounded system, `A`_k z = w* coincides with `A`z = `b`. Since `A`_k vanishes outside the range of `Z`, zhat0, zhat and z are projected onto that range (the coordinates with Z_jj = 0 of a diagonal `Z` are set to exactly 0; the fit is unchanged).

**ρ and `residual`.** ρ (`model.rho`) is the smallest residual norm of the *retained* system `A`_k under the bounds, i.e. within the numerical range of `A` (singular values above the cutoff; an exact zero row adds b_i² to ρ²). `model.residual` = ‖`b` − `A`z‖₂ uses the *original* `A`; it equals ρ (up to solver accuracy) unless singular values were discarded. Both are computed without overflow or underflow (each vector scaled by the power of 2 of its largest entry, exactly): with `C` = [1; 0] and `b` = (s, s), ρ = `residual` = |s| also at s = 10⁻¹⁷⁰ and 10¹⁵⁵. Two consequences follow:

- a fit can be *'optimal'* with ρ > 0, in an inconsistent system ([Example 4](#4-step-2-α-ρ-residual-and-status)) or when `'rcond'` discarded a direction needed for an exact solution ([Example 9](#9-truncation-of-small-singular-values-rcond));
- ρ = 0 means feasibility within the numerical rank, not that `A`z = `b` holds exactly. With `C` = diag(1, 10⁻⁹), `b` = (1, 0) and 1 ≤ x₂ ≤ 2, the default cutoff discards 10⁻⁹, and the fit is *'optimal'* with x = (1, 1), ρ = 0 and `residual` = 10⁻⁹.

Properties of the program:

- it is always feasible, since zhat satisfies its constraints;
- for α > 0 the objective is strictly convex and z* is unique; for α = 0 (Lasso), several minimizers may exist, and the solver returns one of them;
- the residual ‖`b` − `A`_k z*‖₂ = ρ is identical for all α, which only selects among the equally well-fitting solutions;
- for α = 1 and `Z` = I, z* is the minimum-norm solution among all (bounded) least-squares solutions, since zᵀ·zhat0 is constant on {z : `A`_k z = w*};
- for 0 < α < 1, the L1 term grows linearly with the magnitude of the values of z and the squared L2 term quadratically, so the effect of a given α depends on the units of x; α = 0 and α = 1 do not ([Limitations](#limitations));
- without active `bounds` or `'slack_sign'` and with a diagonal `Z`, zhat already satisfies `A`_k z = w* and is the anchor, so z* = zhat for every α (the feasible anchor below), in consistent and inconsistent systems alike. Step 2 changes the estimate only when bounds or signed slacks are present.

**Default α.** If α is not given (`'alpha', []`), α = 1 (Ridge) is used: z* is then unique and, for `Z` = I, the minimum-norm (bounded) least-squares solution, which needs no tuning. α must be a single value in [0, 1]; mclsp has no selection of α by NRMSE (pyclsp removed it in 5.0.0, because all α attain the same residual). α can instead be chosen by cross-validation over the model rows with `clsp_cv_alpha`.

#### Solvers and Verification

In brief: Step 2 returns the anchor without a solver if it is already feasible; otherwise, a convex solver is run, and its solution is verified, polished (see *Polish*) and replaced by zhat (with a warning) if it fails.

Every tolerance of a row or a variable is componentwise and follows the units of `C` and `b`: a row is held to its own terms (|`A`_k|·|z| + |w*|)_i and a variable to its own size, each with an absolute floor equal to the rounding error of the quantity computed, so that a small row or variable is checked in its own scale next to large ones. The floor of row i is fl_i = 10·eps·(|`A`_k|·σ)_i, plus 30·eps·(|U_k|·Σ_k·|V_k|ᵀ·|z|)_i if singular values were discarded (the noise of a truncated `A`_k), where σ_j = max_i (|`A`_k|·|zhat| + |w*|)_i / |a_ij| (over the coefficients above sqrt(eps) of the largest of their column; 0 in no row) is the size of z_j in its largest row: zhat, a least-squares solution, is rounded at about eps·σ_j. A floor in the scale of the largest rows instead accepts small rows missed by up to that floor (30·eps·‖`b`‖₂ is 55 at ‖`b`‖₂ = 8.2·10¹⁵). Two checks of the whole point remain normwise; they can only reject a point and use s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞; 1 if all are 0), the scale of the unknowns: the error in the units of z (an unknown along a small singular value has no size of its own) and the objective. With `'scale', true`, all are taken in u = D⁻¹z.

- **Feasible anchor.** The clipped anchor is returned without a solver if three conditions hold: every component of z_a lies within `tolerance`·|z_a,j| of its bounds (plus the rounding of z_a = `A`_k⁺`b`, 30·eps·(|V_k|·Σ_k⁻¹·|U_k|ᵀ·|`b`|)_j); the error of the clipped anchor in the units of z, ‖`A`_k⁺(`A`_k z − w*)‖₂, is ≤ `tolerance`·s_u; and every row satisfies |`A`_k z − w*|_i ≤ (`tolerance` + 30·eps)·(|`A`_k|·|z| + |w*|)_i + fl_i, each in its own terms. `model.status.final` is then *'optimal'* and `model.status.solver` *'none (anchor feasible)'*. The check of each row matters next to large rows: for x + y = 0, y + z = 1, t = 10⁸ and x ≥ 0, the clipped anchor (0, 1/3, 2/3, 10⁸) misses the first row by 100 %, but by only 1/3 normwise, next to 10⁸, while zhat = (0, 0, 1, 10⁸) is exact; with a floor of 30·eps·‖`b`‖₂ for every row, the clipped anchor (4.6, 4, 2.3, 2.3) missed the rows x₁ + 2x₂ + x₃ + x₄ = 23 and 2(x₂ + x₃ + x₄) = 23 next to x₅ + 2x₆ + 2x₇ = 8.2·10¹⁵ (0 ≤ x₂ ≤ 4, x₃, …, x₇ ≥ 0) by 5.8 (rclsp 3.0.1: *'none (anchor feasible)'*), instead of z* = (7.5, 4, 3.75, 3.75). An anchor that the bounds leave unchanged has objective 0, so it is the minimizer for every α (the unique one for α > 0). If clipping moves the anchor (each component by at most `tolerance` times its own size, plus its rounding), the objective can be positive, and the returned point is optimal only within these tolerances; a component clipped by more is passed to the solver.
- **The clipped anchor is checked as well.** With `C` = [10⁸, 1], `b` = 1 and x₁ = 0, z_a ≈ (10⁻⁸, 10⁻¹⁶) is within the tolerance of the bound, but clipping x₁ to 0 removes 10⁸·10⁻⁸ = 1 from the fit, so the anchor is not used. If the anchor is not feasible and the canonical system has no rows or no columns, the clipped anchor is the exact minimizer and is returned with *'none (no equality rows)'*.
- **Solver.** The program is solved by `linprog` (the dual simplex method) for α = 0 and by `quadprog` (*interior-point-convex*, `OptimalityTolerance` = `ConstraintTolerance` = 10⁻¹⁰, `MaxIterations` = 1000) for α > 0, unless `'solver'` is given (*'quadprog'*, *'linprog'* for α = 0 or *'dual newton'* for α = 1); `quadprog` and `linprog` require the Optimization Toolbox. The exit flags are mapped to the statuses *'optimal'* (1), *'optimal_inaccurate'* (2), *'user_limit'* (0), *'infeasible'* (−2) and *'unbounded'* (−3); the messages of the solvers are not passed on.
- **Retries.** A try is retried if it fails, returns *'optimal_inaccurate'* or fails verification (including the check of every row, see below): the default `quadprog` at α = 1 with the exact dual semismooth Newton method of [mclspl2](https://github.com/econcz/mclspl2), which needs no toolbox (a regularized Newton direction, a line search for the maximizer of the dual along it, exact up to a filter of breakpoints within rounding, and a solve on the identified face if the multipliers stall in floating point); the default `linprog` (α = 0) with `quadprog`; `quadprog` otherwise (0 < α < 1, or given) once more with `OptimalityTolerance` = `ConstraintTolerance` = 10⁻⁸, the default tolerances of CLARABEL, at which its interior point converges also on badly scaled bound rows (at 10⁻¹⁰, it declared feasible programs *'infeasible'* or *'unbounded'*). This takes the place of the retries of rclsp and pyclsp (CLARABEL after OSQP, CLARABEL with `static_regularization_constant` = 10⁻¹²). If the retries fail, a verified *'optimal_inaccurate'* solution of an earlier try is kept. `model.status.solver` reports the solver actually used and `model.status.retry` the reasons of the retries, separated by "; " (empty without one).
- **Scaling of the program.** `quadprog` and `linprog` solve it in the correction y = (u − u_hat)/s_d from the bounded Step 1 fit u_hat (zhat in u), which meets every row (`A`_k u_hat = w*), with s_d = min(‖u_hat − u_a‖∞, s_u) (u_a: the anchor in u): the equality rows become `A`_k y = 0, and each is divided by its own terms at u_hat, (|`A`_k|·|u_hat| + |w*|)_i (at least `tolerance`·(|`A`_k|·σ)_i, σ as above), but by at most s_d times its largest coefficient (above the rounding noise, n·eps·max|`A`_k|), which keeps a row whose terms far exceed the correction at coefficients of order 1. Likewise, each bound is passed to `quadprog` as a row of A·x ≤ b multiplied by s_d/v_j, where v_j = |u_hat_j| is the size of its variable (at least `tolerance`·s_u, at most s_d): an interior-point solver stops near an active bound, not on it, and in the units of s_d it could stop below the bound 0 of a zero cell whose partner in a zero row lay as far above it, so that the point clipped to the bounds missed that row. `linprog` (a simplex method, which meets its bounds exactly) receives the bounds as bounds. The absolute tolerances of the solver thus apply to every row and bound in its own scale and to a correction of order 1; for 0 < α < 1, the objective is ((1 − α)‖d‖₁ + α·s_d·‖d‖₂²)/(1 − α + α·s_d), d = (u − u_a)/s_d, which has the same minimizer and is of order 1 for any s_d. The L1 norm is linearized as |d| ≤ t. Two adaptations of the matrix are specific to MATLAB's solvers: the entries of a truncated `A`_k at its rounding noise (n·eps·max|`A`_k| or below) are passed as 0 (multiplied by s_d divided by the terms of a row whose terms are 0, e.g. a zero total of cells at 0, they became coefficients of 10⁻⁹ that `linprog` and `quadprog` met exactly and that cut the optimum off), and dependent rows (rank(`A`_k) below its number of rows) are passed as an independent subset of the scaled rows, chosen by a QR factorization with column pivoting (the presolve of `quadprog` declared the rows of a rank-deficient table *'infeasible'*, although y = 0 meets them; the right-hand side is 0, so the subset has the same solutions, and every row is verified). The dual Newton method solves min ‖u − u_a‖₂² subject to V_kᵀu = V_kᵀu_hat and all bounds exactly in u.
- **Unreachable bounds.** Bounds that no minimizer can reach are left out: every minimizer satisfies f(z) ≤ f(zhat) for the objective value f(·), hence |z_j − z_a,j| ≤ r = min(f(zhat)/(1 − α), sqrt(f(zhat)/α)) (in u = D⁻¹z with `'scale', true`), and a bound outside z_a,j ± (2r + tol_v) is not passed to the solver. A loose bound far from the solution degrades the solver (with a bound of 10¹² on an inactive coordinate and α = 0.2, CLARABEL in pyclsp returned the objective 0.034409 instead of 0.034395 as *'optimal'*). The verification checks all bounds.
- **Variables held by their rows.** If a row's target w*_i lies within the rounding of its own terms, 30·eps·(|`A`_k|·|u_hat| + |w*|)_i, plus its part on the coefficients counted as rounding noise (plus its floor fl_i), of the smallest (or largest) value that the row can take over the bounds, counting only its coefficients above sqrt(eps) times its largest one, every variable with such a coefficient must lie at the bound that attains it, e.g. every cell of a zero total with x ≥ 0. The solver leaves these variables at its own resolution, and the point clipped to the bounds can miss the row; a value within sqrt(`tolerance`)·max(|u_hat_j|, v_j) of that bound (its own size) is set to it.
- **Verification.** Each solver output is checked, every condition in its own terms:
  - each variable crosses its bounds by at most t_j = sqrt(`tolerance`)·max(|u_hat_j|, v_j), its own size, and the point is then clipped to the bounds;
  - every row satisfies |`A`_k z − w*|_i ≤ sqrt(`tolerance`)·(|`A`_k|·|z| + |w*|)_i + fl_i (after the polishes below);
  - the error in the units of z, ‖`A`_k⁺(`A`_k z − w*)‖₂, is ≤ tol_v = sqrt(`tolerance`)·s_u (≈ 1.2·10⁻⁴·s_u by default), since along a small singular value σ a large error δ in z changes `A`_k z by only σ·δ (with σ = 8.8·10⁻⁸ and 0 ≤ x ≤ 2, the Lasso moved a coordinate of the unique solution (0, 0.663, 0) to 1.98 within the tolerance of the rows; this check refuses such a point);
  - its objective does not exceed that of zhat, which is feasible for the program, by more than sqrt(`tolerance`)·max(f(zhat), `tolerance`·(s_u + s_u²)); a larger objective shows that the solver stopped at a feasible but not minimal point.

  ‖`A`_k z − w*‖₂ is not compared with a tolerance in the scale of the largest rows (before: tol_ve = sqrt(`tolerance`)·f, f ≈ ‖`b`‖₂): it does not see a small row missed by 100 %. If the solver (and the retries) fails, returns a status other than *'optimal'* or *'optimal_inaccurate'* or fails verification, z = zhat is returned with a warning stating the reason. The row and z-units checks are applied once more to the returned z on every path (solver, polish and feasible anchor; z lies within its bounds), so `model.status.final` is never *'optimal'* with a row unmet in these terms or ‖`A`_k⁺(`A`_k z − w*)‖₂ > tol_v (*'fallback: final verification failed: …'* otherwise); a solver solution that misses a row (after the polishes below, which usually meet the rows) leads to the retry, and after the retries zhat, which meets every row, is returned (*'fallback: verification failed: a row of A_k\*z = w\* is unmet by … times its tolerance'*). In the example of *Feasible anchor*, every α returns zhat = (0, 0, 1, 10⁸), *'optimal'*.
- **Units of the tolerances.** tol_v (the solution space, units of z) is reported as `model.status.tol_v`; the rows are checked in their own terms (units of `b`), so that `eq_error` = ‖`A`_k z − w*‖₂ can exceed tol_v when `C` and `b` carry large units.
- **Inaccurate solutions.** An *'optimal_inaccurate'* solution is verified like any other, and other statuses lead to the retries or the fallback. The verification establishes approximate feasibility, not optimality of the Step 2 objective; optimality is established by the polishes (*Polish (α = 1)*, and *Exact polish* for every α with a diagonal `Z`).

The outcome is reported in `model.status`, together with tol_v and the achieved errors of the returned z (`bound_error`, `eq_error` = ‖`A`_k z − w*‖₂), and the residual of the returned z in `model.residual`.

**Polish (α = 1).** A verified solver solution is polished on its active set (in u = D⁻¹z with `'scale', true`):

1. the variables within t_j (their own size, see *Verification*) of a finite bound (the signed slacks at 0 included) are fixed at the bound;
2. the remaining projection, min ‖z_F − z_a,F‖₂ subject to `A`_k(:, F) z_F = w* − `A`_k(:, ¬F) z_¬F, is solved exactly in the basis U_k: z_F = z_a,F + P⁺(r − P z_a,F) with P = U_kᵀ`A`_k(:, F), r = U_kᵀ(w* − `A`_k(:, ¬F) z_¬F) and the pseudoinverse cutoff of the reduced problems of Step 1;
3. the polished point is accepted only if each variable's bound violation is ≤ `tolerance`·max(|u_hat_j|, v_j) (its own size), every row satisfies |`A`_k z − w*|_i ≤ `tolerance`·(|`A`_k|·|z| + |w*|)_i + fl_i, the KKT sign conditions hold for the fixed variables within the same tolerance (the bound multipliers must be ≥ 0 at a lower and ≤ 0 at an upper bound; if the equality multipliers are not unique, a small linear program, solved by `linprog` or, without the Optimization Toolbox, by a dense simplex method, searches for multipliers with the correct signs), and its objective does not exceed that of the solver solution by more than the tolerance of the comparison with zhat.

   A point that fails the check of the rows has the variables that it fixed in its unmet rows released (not those with equal bounds, nor those whose coefficients in these rows are rounding noise) and is projected once more; then the variables that cross a bound by more than their tolerance are fixed again and those whose bound multipliers have the wrong sign are released, until a point is accepted or an active set repeats (at most 21 active sets per detection). A point reached by a release is accepted only if it meets every row and the sign conditions at the rounding level. The check of each row matters when a small variable lies within tol_v of its bound next to large ones: fixing it leaves a small row unmet by 100 %, which a normwise check does not detect (in rclsp 3.0.1, a 2×2 table with row totals (10⁸ + 1, 10⁷), column totals (1, 1.1·10⁸) and x ≥ 0 was returned with the column total 1 fitted as 0); releasing the variable recovers it. The check of the objective matters along a near-null direction of `A`_k(:, F), e.g. two almost equal columns, which can otherwise move z_F far while all other checks pass.

Otherwise, the active set is detected once more within the geometric mean of the two tolerances of each variable, and then within `tolerance`·max(|u_hat_j|, v_j); if these fail as well, the verified solver solution is kept, or, if the first polished point of any detection fails only the check of the rows, the one with the smallest largest ratio of a row's error to its tolerance if that ratio is smaller than for the solver solution. `model.status.polish` reports the outcome (`true` for an accepted point, else `false`; `[]` if Step 2 is skipped). `true` means that the point passed these checks, each row in its own terms plus its floor; it does not guarantee that every small total is met: in a connected block whose rows differ in scale by more than 10¹² ([Connected Blocks](#connected-blocks-and-row-scales)), a small row is met only to the rounding of the large ones. This polish is not applied for α < 1 (see the next paragraph) or to a feasible anchor, which is already exact.

**Exact polish.** With a diagonal `Z`, a verified solver solution (for α = 1, after *Polish (α = 1)*) is replaced by the exact minimizer of the Step 2 program, found by a primal active-set method started from it (in u = D⁻¹z with `'scale', true`): every variable is free or fixed at a bound or at its anchor value (where |u_j − u_a,j| has its kink), the equality problem on the free variables is solved through the pseudoinverse of their columns of `A`_k (its rows and its part along their null space separately, so that a tiny α does not cancel against the anchor; for α = 0, a linear program, by simplex-like steps), a variable that reaches a bound or its anchor value is fixed there, and the fixed variable whose optimality condition is violated most is released, until all of them hold (the multipliers of the kinks and bounds are found by a small linear program, solved by `linprog` with the dual simplex method or, without the Optimization Toolbox, by a dense simplex method). Every tolerance is that of its own terms: a row is met within 10·eps·(n_i + 1)·(|`A`_k|·|u| + |w*|)_i (n_i: its coefficients above the rounding noise), plus its floor fl_i; a variable lies on a bound or its anchor value within the rounding of its own value (and anchor) plus the largest move that keeps each of its rows within its tolerance; an optimality condition holds within the rounding of its own terms. The polished point is accepted only if it meets every row in these terms and ‖`A`_k⁺(`A`_k z − w*)‖₂ ≤ tol_v, and its objective does not exceed that of the solver solution by more than the tolerance of the comparison with zhat; otherwise, or if the method does not converge (a repeated active set, also under Bland's rule), the verified solver solution is kept with `model.status.polish` `false`, without a warning. An interior-point solver meets the optimality conditions only relative to its largest terms: x + y = 3 with 0 ≤ x ≤ 2, y ≥ 0, next to an independent block with the total 2·10⁸, was returned by rclsp 3.0.1 at α = 0.35 as (x, y) = (0, 2073.7), *'optimal_inaccurate'*, instead of (1.5, 1.5); it is now exact for every α. At α = 1, *Polish (α = 1)* detects the active set within tolerances of the largest values: with `C` = [[1, 1, 0, 1], [0, 1, 1, 0]], `b` = (S + 27, 54 − S), −20 ≤ x₂ ≤ 70, x₄ ≤ 0 and S = 10¹⁰, it fixed x₂ at its bound −20 instead of 27, *'optimal'*; the exact polish returns 27 (to the rounding of S). The exact polish is not applied with a non-diagonal `Z` or to a feasible anchor.

### Connected Blocks and Row Scales

The rows of `A`·`Z` and its unknowns form connected blocks: two rows belong to one block if a chain of exact nonzero coefficients joins them (e.g. the totals of one table; two tables with no cell in common are two blocks). The blocks share no unknown, so the least-squares problem of Step 1 and the program of Step 2 separate into one problem per block, but a joint computation mixes them at the rounding level of the largest ones: with `C` = I₂, `b` = (1, 10¹⁵) and 0 ≤ x₁ ≤ 2, rclsp 3.0.1 returned zhat = (0, 10¹⁵) with ρ = 1.

- **Split.** With `r` = 1 (or without `M` rows) and a diagonal `Z`, the blocks are found from the exact nonzeros of `A`·`Z` (no threshold). If their scales differ by more than 10⁶ (the scale of a block is its largest row term |b_i| + (|`A`|·|c|)_i, with c the point of the bounds nearest 0, and a block of scale 0 differs from any other), each block is solved as a model of its own: Step 1 and Step 2, with all their tolerances at its own scales, but with the singular-value cutoff of the whole model (`rcond`·σ_max of `A`·`Z`), so that the split changes the computation, not the estimator. Otherwise (similar scales, one block, a non-diagonal `Z` or `r` > 1 with `M` rows), the model is solved whole.
- **Assembly.** `zhat0`, `zhat`, `z`, `fixed` and `fixed_at` are assembled from the blocks. An unknown in no row takes its anchor 0 clipped to its bounds. A zero row adds b_i² to ρ² (see *Exact zero rows* in [Step 1](#step-1-pseudoinverse-estimate)). `rank` is the sum of the block ranks; `sv_discarded` joins their discarded values and pads with zeros to min(m, n) − `rank` values. The reported `step1` is the first status other than *'converged'* if there is one. `final` is the first fallback, else *'optimal_inaccurate'* if any block has it, else *'optimal'*. A block that falls back supplies its own zhat; the other blocks keep their solutions. `solver` lists distinct solver names (else the first *'none (…)'*) and `retry` joins retry reasons with "; ". `polish` is `true` if at least one solver was attempted and all such blocks were polished. `tol_v` and `kkt_error` take the block maxima; `residual`, `bound_error` and `eq_error` describe the assembled model.
- **Supported range.** Within a connected block, every tolerance is componentwise, but the SVD, the least-squares solves and the solvers mix its rows at about eps times the largest of them. A row is therefore met to its own terms only while the row scales (|`A`|·|zhat| + |`b`|)_i of its block differ by at most 10¹² (eps·10¹² ≈ 2·10⁻⁴ of the small rows' terms); a row whose terms are rounding noise (e.g. a zero total of cells at 0) does not count. Beyond that, a warning says that the small rows may be inaccurate, and *'optimal'* or `status.polish` `true` do not guarantee that they are met. The limit has a margin: in external tests of pyclsp, the first failures appeared at about 5·10¹⁴.

### Choosing α by Cross-Validation

`clsp_cv_alpha` splits the model rows (`M`) at random into K folds; the constraint rows `C` are never held out. For every candidate α, it refits the model without each fold (with the fitted settings, `cond_tolerance` and the solver of the fit included), predicts the held-out `b`_M by `M`x and reports the mean and standard deviation of the prediction RMSE over the folds. The largest valid α (α = 1 if it is a candidate) is selected if its mean RMSE lies within `tolerance`·max(m, rms(`b`_M)) of the smallest mean RMSE m; otherwise the α with the smallest mean RMSE is selected, so that between other α whose mean RMSEs agree up to rounding the choice depends on rounding (and mclsp, rclsp and pyclsp can select different α).

- **When the comparison is uninformative.** α can change the estimate only with active bounds or signed slacks. No refit is made, and `informative` is `false` (with `best` = 1 and a warning), if there are no model rows, fewer model rows than folds, `'final', false` or no active bounds or signed slacks with a diagonal `Z` (Step 2 then returns zhat for every α). After the refits, the result is also uninformative if all α give the same mean RMSE within this tie tolerance.
- **Failed fold fits.** A fold fit is valid only if Step 1 converged (`status.step1` *'converged'* or *'bvls fallback'*) and Step 2 returned a verified solution, not a fallback to zhat. A failed fit of α = 1 or α = 0 is retried once with the other solver (the dual Newton method for α = 1, `quadprog` for α = 0, unless the failed fit already used it).

  An α with a failed fold is excluded from the selection (mean and standard deviation `NaN`) and reported in `valid` and `failures` (α, fold, reason) with a warning; candidates are never averaged over different fold subsets, so all compared means rest on the same folds. If fewer than two α remain valid, the result is not informative (`best` = 1, or `NaN` if no α or α = 1 itself is invalid).
- **What the scores mean.** They are prediction diagnostics under the chosen fold design. Random folds assume that holding out rows suits the application: time-dependent data need a blocked or forward design, which `clsp_cv_alpha` does not provide, and constraint rows derived from the outcomes (e.g. totals computed from the observed `b`_M) leak the held-out outcomes into the fit and should be avoided or rebuilt per fold. The candidates between 0 and 1 also depend on the units of x, so the same data in other units can select another α ([Limitations](#limitations)).

### Diagnostics

All diagnostics below are heuristic: none of them has a demonstrated statistical coverage or significance level.

- **Condition numbers.** `kappaC` = κ(C_canon), where C_canon = [`C` `S` 0] are the constraint rows of `A`; `kappaB` = κ(`A`·C_canon⁺); `kappaA` = κ(`A`). κ = σ_max / σ_min over the singular values σ > `cond_tolerance`·σ_max (default 1e-14), which keeps the results reproducible across platforms. They are computed from `A` itself and do not depend on `'rcond'`.
- **Goodness of fit.** NRMSE = ‖`b` − `A`z‖₂ / (√N·sd(`b`)), with N the number of rows of `A` and the population standard deviation; `nrmse_partial` and `r2_partial` = 1 − ‖`b`_M − `M`x‖² / ‖`b`_M − mean(`b`_M)‖² use the model rows only. A zero standard deviation yields `Inf` (NRMSE) or `NaN` (R²); both partial statistics are `NaN` without model rows.
- **RMSA and correlogram.** The total root mean square alignment of the constraint rows c_i of C_canon is RMSA = sqrt(2 / (k(k−1)) · Σ_{i<j} cos²(c_i, c_j)), and the row-wise one RMSA_i = sqrt(1 / (k−1) · Σ_{j≠i} cos²(c_i, c_j)).

  `clsp_corr` deletes each constraint row in turn, refits the model with the fitted settings (`cond_tolerance` and the solver of the fit included) and reports the changes of κ, NRMSE and the norms of zhat, z and x (k refits, which can be slow; the norms are range-safe). Refits whose Step 1 did not converge or whose Step 2 fell back to zhat are counted (`failures` in the result) and reported by one summary warning (count and reasons) after the loop; the same applies to the refits of `clsp_ttest(model, 'simulate', true)`.
- **t-test.** `clsp_ttest` builds a sample of `sample_size` NRMSE values under H₀ and runs a one-sample t-test of H₀: *mean of the sampled NRMSE = observed NRMSE*, t = (NRMSE − mean) / (sd/√B), df = B − 1, with B = `sample_size`.
  - The bootstrap (default) resamples the fitted residuals with replacement. Their expected sum of squares equals the observed one, so the null mean is close to the observed NRMSE by construction: the test checks the resampling variability, not the goodness of fit.
  - The simulation (`'simulate', true`) replaces `b` (or only `b`_M, with `'partial', true`) by draws from a standard normal, a uniform (on (−1, 1)) or a Laplace (scale 1) distribution and re-estimates the model with the fitted settings; it tests whether the observed NRMSE equals the mean NRMSE of a pure-noise right-hand side.
  - `p_one_left` = P(T ≤ t) and `p_one_right` = P(T ≥ t) are the tail probabilities of the t statistic (T ~ t(B − 1); `p_one_right` is computed from the upper tail, not as 1 − `p_one_left`, which was 0 for a large t), and `p_two_sided` = 2·P(T ≥ |t|).
  - The test compares the observed value with the mean of the sampled values, not with their spread, i.e. it does not locate the observed value within the null sample. Its denominator sd/√B is the Monte Carlo standard error, which shrinks as `sample_size` grows, so any nonzero difference becomes significant with enough draws, whereas a zero difference does not tend to significance; finite-sample p-values need not decrease monotonically with `sample_size`. The p-values are therefore descriptive.
- **Sensitivity bands.** z ∓ |z|·κ(`A`)·‖`b` − `A`z‖₂ / ‖`b`‖₂ (and the corresponding parts for x and y; `z_lower`, `z_upper`) are a condition-weighted measure of sensitivity. They have zero width for exact fits or zero components, are unbounded (`-Inf`, `Inf`) for `b` = 0 (previously `NaN` = 0·`Inf`) and imply no statistical coverage.

## Examples

Each example below is self-contained; the output shown was produced by running it with mclsp 1.1.2 (MATLAB R2026b with the Optimization Toolbox, macOS arm64). Examples 2, 4, 8–10 and 12 use no random data and reproduce the output of the corresponding pyclsp examples (except the Lasso solution of Example 4, see there); the random data of the others are drawn with MATLAB's `rng` and `randn`, so they differ from those of pyclsp, rclsp and CLSPModels.jl.

### 1. Quick Example: CMLS (RP)

```matlab
% CMLS (RP), based on known stationary points and curvature signs of
% y = D*x + e, x to be estimated

rng(123456789);

% sample (dataset): a cubic trend on an ordered grid
% number of observations in D
k      = 100;
% known value f(1), the sum of coefficients
c      = 3;
% ordered grid, t_1 < ... < t_k
t      = linspace(-1, 1, k)';
D      = [ones(k, 1), t, t.^2, t.^3];               % D = [1, t, t^2, t^3]
b_true = [2; -3; 0; 4];                             % f(t) = 2 - 3t + 4t^3
% known stationary points, f'(t_s) = 0
t_s    = [-0.5; 0.5];
% y_t = D*b_true + e_t, e ~ N(0, 0.5^2)
y      = D * b_true + 0.5 * randn(k, 1);

% model
% c, zeros (curvature rows and stationary points), values of y_t
b      = [c; zeros(k, 1); zeros(2, 1); y];
C      = [ones(1, 4);                               % a row of ones, f(1)
          % the 2nd derivatives f''(t_i)
          zeros(k, 2), 2 * ones(k, 1), 6 * t;
          % the 1st derivatives f'(t_s)
          zeros(2, 1), ones(2, 1), 2 * t_s, 3 * t_s.^2];
S      = [zeros(1, k);                              % a zero vector
          % S_ii = +1: f''(t_i) <= 0 (t_i < 0),
          % S_ii = -1: f''(t_i) >= 0 (t_i > 0)
          diag(-sign(t));
          zeros(2, k)];                             % a zero matrix
% a solution without refinement (r = 1)
% unique, minimum-norm (alpha = 1)
% s >= 0: the curvature rows are inequalities
model  = clsp('problem', 'cmls', 'b', b, 'C', C, 'S', S, 'M', D, ...
              'r', 1, ...
              'alpha', 1, ...
              'slack_sign', true);

% results
x      = model.x(:);
fprintf('true beta (x_M):    %s\n', mat2str(b_true', 4));
fprintf('beta hat (x_M hat): %s\n', mat2str(round(x', 4)));
fprintf('f(1) = sum of beta hat (c = 3 in the first row of C): %.4f\n', sum(x));
fprintf('f''(t_s) at t_s = -0.5, 0.5: %s\n', ...
        mat2str(round((C(end-1:end, :) * x)', 4)));
fprintf('share of points with the known sign of f''''(t_i): %.4f\n', ...
        mean(sign(C(2:k+1, :) * x) == sign(t)));
clsp_summary(model)

[res, model] = clsp_ttest(model, 'sample_size', 30, 'seed', 123456789, ...
                          'partial', true);
fprintf(['bootstrap, NRMSE_partial: nrmse = %.4f, mean_null = %.4f, ', ...
         'p_two_sided = %.4g\n'], ...
        res.nrmse, res.mean_null, res.p_two_sided);
```

Output:

```text
true beta (x_M):    [2 -3 0 4]
beta hat (x_M hat): [2.0406 -3.1879 -0.0964 4.1706]
f(1) = sum of beta hat (c = 3 in the first row of C): 2.9270
f'(t_s) at t_s = -0.5, 0.5: [0.0364 -0.1563]
share of points with the known sign of f''(t_i): 1.0000
Estimator Configuration:
  Generalized inverse:    Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (alpha):            1
  Bounds (x):                     none
  Slack sign (S >= 0):            true
  Column scaling:                false
  Fixed variables:                   0

Numerical Stability:
  kappaC:                     497.9235
  kappaB:                      13.3661
  kappaA:                     767.1142
  rank:                            104

Goodness of Fit:
  r2_partial:                   0.6906
  nrmse:                        0.2949
  nrmse_partial:                0.5562
  z_lower:        min=-4338.1654  max=  -10.3298  mean=-2106.3933  sd= 1284.2204
  z_upper:        min=   10.4499  max= 4388.5981  mean= 2130.7538  sd= 1299.3071
  x_lower:        min= -717.5017  max=  -16.7703  mean= -410.0361  sd=  302.0100
  x_upper:        min=   16.5776  max=  725.8429  mean=  411.4996  sd=  303.7005
  y_lower:        min=-4338.1654  max=  -10.3298  mean=-2174.2476  sd= 1261.8141
  y_upper:        min=   10.4499  max= 4388.5981  mean= 2199.5240  sd= 1276.4832
bootstrap, NRMSE_partial: nrmse = 0.5562, mean_null = 0.5600, p_two_sided = 0.5912
```

The model rows are the 100 observations; the constraint rows carry the prior information: f(1) = 3 (the row of ones), the signs of the curvature f''(t_i) (negative for t_i < 0, positive for t_i > 0) and the stationary points f'(±0.5) = 0. Like all rows of `A`, the constraint rows are fitted in least squares together with the observations rather than imposed (f(1) = 2.9270, f'(t_s) = (0.0364, −0.1563)).

With `'slack_sign', true`, the curvature rows are inequalities: a row whose sign holds is free, since its slack takes up the gap, and a violated row becomes a least-squares row with its slack fixed at 0 (here, all points have the known sign, so no slack is fixed). Without `slack_sign`, the slacks are free, and the curvature rows have no effect (Example 3).

### 2. AP (TM) with Non-Negativity Bounds

```matlab
% AP (TM), based on known row and column sums of X (3 x 3), X to be estimated

% model
m       = 3; p = 3;                                 % dimensions of X
b       = [1 10 10, ...                             % row sums
           1 10 10];                                % column sums
model_u = clsp('problem', 'ap', 'b', b, 'm', m, 'p', p);     % x unbounded
model_b = clsp('problem', 'ap', 'b', b, 'm', m, 'p', p, ...
               'bounds', [0 Inf]);                  % x >= 0

% results
disp('X hat (unbounded):');
disp(round(model_u.x, 4));
disp('X hat (''bounds'', [0 Inf]):');
disp(round(model_b.x, 4));
fprintf('fixed components of z: %s at pass %s\n', ...
        mat2str(find(model_b.fixed)'), ...
        mat2str(model_b.fixed_at(model_b.fixed)'));
fprintf('row sums:    %s\n', mat2str(round(sum(model_b.x, 2)', 4)));
fprintf('column sums: %s\n', mat2str(round(sum(model_b.x, 1), 4)));
fprintf('residual:    %.6f\n', model_b.residual);
```

Output:

```text
X hat (unbounded):
   -1.6667    1.3333    1.3333
    1.3333    4.3333    4.3333
    1.3333    4.3333    4.3333

X hat ('bounds', [0 Inf]):
         0    0.5000    0.5000
    0.5000    4.7500    4.7500
    0.5000    4.7500    4.7500

fixed components of z: 1 at pass 1
row sums:    [1 10 10]
column sums: [1 10 10]
residual:    0.000000
```

Without bounds, the minimum-norm estimate contains a negative cell (x(1, 1) = −1.6667). With `'bounds', [0 Inf]`, x(1, 1) (component 1 of z) is fixed at 0 in the first pass of Step 1 and the remaining cells are re-estimated, so that the estimate is non-negative and reproduces the row and column sums [1, 10, 10] exactly. Step 2 (with the default α = 1) returns the same matrix here, which is the minimum-norm non-negative solution of the row and column sums.

### 3. Inequality Constraints via `'S'` and `'slack_sign'`

```matlab
% CMLS (RP) with an inequality restriction beta_1 + beta_2 <= 1 encoded in S

rng(1);

% sample (dataset)
k      = 50;                                        % number of observations
% constant, regressor ~ N(0,1)
D      = [ones(k, 1), randn(k, 1)];
b_true = [0.8; 0.6];                                % beta_1 + beta_2 = 1.4
y      = D * b_true + 0.1 * randn(k, 1);

% model: beta_1 + beta_2 + s = 1, where S_11 = +1 encodes <= if s >= 0
C      = [1 1];
S      = 1;
cases  = {'free slack     ', 1, false; 's >= 0         ', 1, true; ...
          's >= 0, row x1e3', 1e3, true};
for q = 1:size(cases, 1)
    w     = cases{q, 2};
    model = clsp('problem', 'cmls', 'C', w * C, 'S', w * S, 'M', D, ...
                 'b', [w; y], 'slack_sign', cases{q, 3}, 'alpha', 1);
    fprintf('%s: beta hat = %s, sum = %.4f, s = %.4f, kappaA = %.1f\n', ...
            cases{q, 1}, mat2str(round(model.x(:)', 4)), sum(model.x(:)), ...
            model.y(1), model.kappaA);
end
```

Output:

```text
free slack     : beta hat = [0.7934 0.5734], sum = 1.3668, s = -0.3668, kappaA = 7.4
s >= 0         : beta hat = [0.786 0.5662], sum = 1.3522, s = 0.0000, kappaA = 7.4
s >= 0, row x1e3: beta hat = [0.6081 0.3919], sum = 1.0000, s = 0.0000, kappaA = 431.0
```

With a free slack, the inequality row is absorbed by s and has no effect: the estimate equals ordinary least squares, and s < 0 means that the row is satisfied as "≥".

With `'slack_sign', true`, s is fixed at 0, and the row becomes an equality least-squares row on its violated side, which pulls the sum toward 1 but is traded off against the 50 model rows. Scaling the row by a large weight makes it nearly binding (sum ≈ 1), at the cost of a larger κ(`A`): a penalty approach, not a hard constraint.

### 4. Step 2: α, ρ, Residual and Status

```matlab
% AP (TM) with inconsistent totals (row sums: 21, column sums: 22) and x >= 0

b      = [1; 10; 10;                                % row sums
          1; 10; 11];                               % column sums
for alpha = [0, 0.5, 1]                             % Lasso, Elastic Net, Ridge
    model = clsp('problem', 'ap', 'b', b, 'm', 3, 'p', 3, ...
                 'bounds', [0 Inf], 'alpha', alpha);
    st    = model.status;
    fprintf(['alpha = %.1f: step1 = %s, final = %s, solver = %s, ', ...
             'bound_error <= tol_v: %d\n'], ...
            alpha, st.step1, st.final, st.solver, st.bound_error <= st.tol_v);
    fprintf('  rho = %.4f, residual = %.4f\n', model.rho, model.residual);
    disp(round(model.x, 4))
end
disp('anchor zhat0 (unbounded Step 1 estimate):')
disp(round(reshape(model.zhat0(1:9), 3, 3)', 4))
```

Output:

```text
alpha = 0.0: step1 = converged, final = optimal, solver = LINPROG, bound_error <= tol_v: 1
  rho = 0.4082, residual = 0.4082
         0         0    1.1667
         0    5.1111    5.0556
    0.8333    4.7222    4.6111

alpha = 0.5: step1 = converged, final = optimal, solver = QUADPROG, bound_error <= tol_v: 1
  rho = 0.4082, residual = 0.4082
         0    0.4167    0.7500
    0.4167    4.7083    5.0417
    0.4167    4.7083    5.0417

alpha = 1.0: step1 = converged, final = optimal, solver = QUADPROG, bound_error <= tol_v: 1
  rho = 0.4082, residual = 0.4082
         0    0.4167    0.7500
    0.4167    4.7083    5.0417
    0.4167    4.7083    5.0417

anchor zhat0 (unbounded Step 1 estimate):
   -1.7222    1.2778    1.6111
    1.2778    4.2778    4.6111
    1.2778    4.2778    4.6111
```

The row sums (21) and the column sums (22) cannot both be met, so the smallest achievable residual under x ≥ 0 is ρ = 0.4082, which all three values of α attain (`residual` = `rho`); α only selects among the equally well-fitting non-negative solutions by their L1 and/or L2 distance to the unbounded anchor `zhat0`.

The Lasso minimizer (α = 0) is not unique here: `linprog` returns another minimizer (a vertex of the optimal set) than CLARABEL in pyclsp, rclsp and CLSPModels.jl, with the same objective, and the exact polish keeps it; the Elastic Net and Ridge solutions are unique and agree with them.

### 5. Diagnostics: `clsp_summary`, `clsp_corr`, `clsp_ttest`

```matlab
% CMLS (RP) with three linear restrictions on beta, followed by diagnostics

rng(42);

% sample (dataset)
k      = 40;                                        % number of observations
% constant, regressors ~ N(0,1)
D      = [ones(k, 1), randn(k, 2)];
b_true = [1; 0.7; 0.3];
y      = D * b_true + 0.5 * randn(k, 1);

% model
C      = [0 1 1                                     % beta_2 + beta_3 = 1
          1 1 0                                     % beta_1 + beta_2 = 1.7
          % beta_1 + beta_2 + beta_3 = 2
          1 1 1];
model  = clsp('problem', 'cmls', 'C', C, 'M', D, 'b', [1; 1.7; 2; y], ...
              'alpha', 1);

% results
fprintf('beta hat:     %s\n', mat2str(round(model.x(:)', 4)));
fprintf('C * beta hat: %s\n', mat2str(round((C * model.x(:))', 4)));

[cr, model] = clsp_corr(model);                     % one refit per C row
disp('Correlogram:')
for name = fieldnames(cr)'
    fprintf('  %-13s %s\n', name{1}, mat2str(round(cr.(name{1})(:)', 4)));
end
[cr, model] = clsp_corr(model, 'threshold', 0.7);
fprintf('rows with RMSA_i >= 0.7: %s\n', mat2str(cr.constraint(:)'));

% includes RMSA after clsp_corr
clsp_summary(model)

cases  = {'bootstrap, NRMSE         ', {}; ...
          'bootstrap, NRMSE_partial ', {'partial', true}; ...
          'simulation, NRMSE_partial', {'partial', true, 'simulate', true}; ...
          'simulation (uniform)     ', {'partial', true, 'simulate', true, ...
                                        'distribution', 'uniform'}; ...
          'simulation (Laplace)     ', {'partial', true, 'simulate', true, ...
                                        'distribution', 'laplace'}};
for q = 1:size(cases, 1)
    res = clsp_ttest(model, 'sample_size', 50, 'seed', 42, cases{q, 2}{:});
    fprintf('%s: nrmse = %.4f, mean_null = %.4f, p_two_sided = %.4g\n', ...
            cases{q, 1}, res.nrmse, res.mean_null, res.p_two_sided);
end
```

Output:

```text
beta hat:     [0.9469 0.7504 0.4401]
C * beta hat: [1.1905 1.6972 2.1373]
Correlogram:
  constraint    [1 2 3]
  rmsa_i        [0.677 0.677 0.8165]
  rmsa_dkappaC  [-2.6029 -2.6029 -4.0964]
  rmsa_dkappaB  [-1.73 -1.9699 -3.0864]
  rmsa_dkappaA  [-0.0199 0.0095 -0.0238]
  rmsa_dnrmse   [-0.0009 0.0023 0.0043]
  rmsa_dzhat    [0.0032 -0.0001 0.0048]
  rmsa_dz       [0.0032 -0.0001 0.0048]
  rmsa_dx       [0.0032 -0.0001 0.0048]
  rmsa          0.7265
  failures      0
rows with RMSA_i >= 0.7: 3
Estimator Configuration:
  Generalized inverse:    Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (alpha):            1
  Bounds (x):                     none
  Slack sign (S >= 0):           false
  Column scaling:                false
  Fixed variables:                   0

Numerical Stability:
  kappaC:                       5.8284
  kappaB:                       4.7967
  kappaA:                       1.3396
  rank:                              3
  rmsa:                         0.7265
  i:              min=    0.6770  max=    0.8165  mean=    0.7235  sd=    0.0805
  dkappaC:        min=   -4.0964  max=   -2.6029  mean=   -3.1007  sd=    0.8622
  dkappaB:        min=   -3.0864  max=   -1.7300  mean=   -2.2621  sd=    0.7239
  dkappaA:        min=   -0.0238  max=    0.0095  mean=   -0.0114  sd=    0.0182
  dnrmse:         min=   -0.0009  max=    0.0043  mean=    0.0019  sd=    0.0026
  dzhat:          min=   -0.0001  max=    0.0048  mean=    0.0026  sd=    0.0025
  dz:             min=   -0.0001  max=    0.0048  mean=    0.0026  sd=    0.0025
  dx:             min=   -0.0001  max=    0.0048  mean=    0.0026  sd=    0.0025

Goodness of Fit:
  r2_partial:                   0.8078
  nrmse:                        0.4324
  nrmse_partial:                0.4384
  z_lower:        min=    0.2545  max=    0.5474  mean=    0.4119  sd=    0.1477
  z_upper:        min=    0.6258  max=    1.3463  mean=    1.0130  sd=    0.3633
  x_lower:        min=    0.2545  max=    0.5474  mean=    0.4119  sd=    0.1477
  x_upper:        min=    0.6258  max=    1.3463  mean=    1.0130  sd=    0.3633
  y_lower:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
  y_upper:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
bootstrap, NRMSE         : nrmse = 0.4324, mean_null = 0.4271, p_two_sided = 0.4584
bootstrap, NRMSE_partial : nrmse = 0.4384, mean_null = 0.4341, p_two_sided = 0.4981
simulation, NRMSE_partial: nrmse = 0.4384, mean_null = 0.9474, p_two_sided = 6.57e-25
simulation (uniform)     : nrmse = 0.4384, mean_null = 0.9972, p_two_sided = 5.474e-65
simulation (Laplace)     : nrmse = 0.4384, mean_null = 0.9798, p_two_sided = 1.476e-68
```

The constraint rows are least-squares rows, so the estimate does not satisfy the restrictions exactly (`C * beta hat`). `clsp_corr` refits the model without each constraint row in turn, returns the correlogram with the total RMSA, and adds the RMSA block to `clsp_summary`; `'threshold', 0.7` limits the output to the rows with RMSA_i ≥ 0.7.

The bootstrap t-tests have null means close to the observed values by construction; the simulated tests compare the observed NRMSE_partial with the one obtained when `b`_M is noise (by default, N(0, 1); `'distribution', 'uniform'`: U(−1, 1); `'laplace'`: the standard Laplace distribution).

### 6. Choosing α by Cross-Validation: `clsp_cv_alpha`

```matlab
% AP (TM) 4x4 with known totals and 8 noisy known cells, alpha chosen by
% cross-validation

rng(7);

% data: true X with empty cells, its row and column sums and 8 known cells
m      = 4; p = 4;                                  % dimensions of X
X_true = 3 * rand(m, p);
X_true(rand(m, p) < 0.3) = 0;                       % empty cells
cells  = randperm(m * p, 8);                        % known cells (row by row)
I      = eye(m * p);
M      = I(cells, :);                               % selection rows
Xt     = X_true';
draw_b = @() [sum(X_true, 2);                       % row sums
              sum(X_true, 1)';                      % column sums
              Xt(cells)' + 0.3 * randn(8, 1)];      % noisy cells

% not informative: without bounds, Step 2 returns zhat for every alpha
% (no refits)
w      = warning('off', 'mclsp:warn');              % "not informative"
model  = clsp('problem', 'ap', 'm', m, 'p', p, 'M', M, 'b', draw_b());
res    = clsp_cv_alpha(model, 'folds', 4, 'seed', 7);
fprintf('unbounded: %d - %s\n', res.informative, res.reason);

% x >= 0: a small Monte Carlo study, alpha chosen by 4-fold CV in each
% replication
selected = zeros(20, 1); informative = 0;
err_cv = zeros(20, 1); err_1 = zeros(20, 1);
for rep = 1:20
    model = clsp('problem', 'ap', 'm', m, 'p', p, 'M', M, 'b', draw_b(), ...
                 'bounds', [0 Inf]);                % alpha = 1 (default)
    x_1   = model.x;
    [res, model] = clsp_cv_alpha(model, 'folds', 4, 'seed', rep, ...
                                 'refit', true);    % refit with the best alpha
    if res.informative && informative == 0          % first informative
        fprintf('x >= 0, replication %d: %s\n', rep, res.reason);
        fprintf('  alpha:        %s\n', mat2str(res.alpha(:)'));
        fprintf('  cv_rmse_mean: %s\n', ...
                mat2str(round(res.cv_rmse_mean(:)', 4)));
        fprintf('  best:         %g\n', res.best);
    end
    informative   = informative + res.informative;
    selected(rep) = model.alpha;
    err_cv(rep)   = sqrt(mean((model.x(:) - X_true(:)).^2));
    err_1(rep)    = sqrt(mean((x_1(:) - X_true(:)).^2));
end
warning(w);
[values, ~, k] = unique(selected);
fprintf('informative replications: %d of 20\n', informative);
fprintf('selected alpha: %s\n', ...
        strjoin(arrayfun(@(a, n) sprintf('%g => %d', a, n), values', ...
                         accumarray(k, 1)', 'UniformOutput', false), ', '));
fprintf('RMSE of X hat: alpha by CV = %.4f, alpha = 1 = %.4f\n', ...
        mean(err_cv), mean(err_1));
```

Output:

```text
unbounded: 0 - no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every alpha
x >= 0, replication 1: smallest mean RMSE
  alpha:        [0 0.25 0.5 0.75 1]
  cv_rmse_mean: [0.5749 0.5717 0.5717 0.5717 0.5717]
  best:         1
informative replications: 20 of 20
selected alpha: 0 => 11, 0.25 => 2, 0.5 => 1, 0.75 => 1, 1 => 5
RMSE of X hat: alpha by CV = 0.5542, alpha = 1 = 0.5448
```

Without bounds, `clsp_cv_alpha` makes no refit: the second step returns zhat for every α, so the folds cannot distinguish them, and the result is marked as not informative with `best` = 1 (a warning, turned off here with its identifier `mclsp:warn`).

With x ≥ 0, α can change the estimate, but only in the directions left free by the totals, the known cells and the bounds; here, the result is informative in all 20 replications, but the mean RMSEs differ only slightly, and the α selected by cross-validation does not improve the estimate of X over the default α = 1 (mean RMSE 0.5542 vs. 0.5448). In a simulation, `informative` and `reason` should be recorded together with `best`, since a result that is not informative returns α = 1 by construction.

### 7. Subspace Restriction with `'Z'`

```matlab
% Linear regression with 4 regressors, the 4th coefficient excluded by a
% diagonal Z

rng(3);

% sample (dataset)
k       = 30;                                       % number of observations
% constant, regressors ~ N(0,1)
D       = [ones(k, 1), randn(k, 3)];
y       = D * [1; 0.5; -0.5; 0] + 0.2 * randn(k, 1);

% model: M = D only (a general problem without C rows)
Z       = diag([1 1 1 0]);                          % Z_44 = 0 excludes x_4
model_I = clsp('M', D, 'b', y);                     % Z = I (Moore-Penrose)
model_Z = clsp('M', D, 'b', y, 'Z', Z);             % Bott-Duffin
ols     = D(:, 1:3) \ y;                            % OLS without the 4th column

% results
labels  = {'Z = I               ', 'Z = diag(1, 1, 1, 0)'};
models  = {model_I, model_Z};
for q = 1:2
    s = clsp_summary(models{q});
    fprintf('%s: x = %s, rank = %d, residual = %.4f, inverse = %s\n', ...
            labels{q}, mat2str(round(models{q}.x(:)', 4)), models{q}.rank, ...
            models{q}.residual, s.inverse);
end
fprintf('OLS on columns 1-3  : x = %s\n', mat2str(round(ols', 4)));
```

Output:

```text
Z = I               : x = [1.0239 0.6207 -0.5245 -0.0288], rank = 4, residual = 1.0352, inverse = Moore-Penrose
Z = diag(1, 1, 1, 0): x = [1.0282 0.6171 -0.5206 0], rank = 3, residual = 1.0473, inverse = Bott-Duffin
OLS on columns 1-3  : x = [1.0282 0.6171 -0.5206]
```

A diagonal `Z` with `Z`_jj = 0 excludes component j of z from the estimation: x_4 is exactly 0, the effective rank drops from 4 to 3, and the other coefficients equal the ordinary least-squares estimate without the fourth column.

### 8. Residual-Sign Refinement (`'r'` > 1)

```matlab
% General problem: the constraint row x_1 + x_2 = 1 conflicts with the model
% rows x_1 = 1, x_2 = 2

C      = [1 1];                                     % x_1 + x_2 = 1
M      = eye(2);                                    % x_1 = 1, x_2 = 2
b      = [1; 1; 2];
for r = [1, 3, 10]
    model = clsp('C', C, 'M', M, 'b', b, 'r', r);
    fprintf('r = %-2d: iterations = %d, x = %s, y_res = %s, C*x = %.4f\n', ...
            r, model.r, mat2str(round(model.x(:)', 4)), ...
            mat2str(round(model.y(:)', 4)), C * model.x(:));
    fprintf('        nrmse = %.4f, nrmse_partial = %.4f, step1 = %s\n', ...
            model.nrmse, model.nrmse_partial, model.status.step1);
end
```

Output:

```text
r = 1 : iterations = 1, x = [0.3333 1.3333], y_res = zeros(1,0), C*x = 1.6667
        nrmse = 1.4142, nrmse_partial = 1.3333, step1 = converged
r = 3 : iterations = 3, x = [0.25 0.75], y_res = [-0.75 -1.25], C*x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
r = 10: iterations = 3, x = [0.25 0.75], y_res = [-0.75 -1.25], C*x = 1.0000
        nrmse = 0.0000, nrmse_partial = 2.0616, step1 = converged
```

With `r` = 1, all three rows are fitted in least squares, and the constraint row is not met (`C*x` = 1.6667). With `r` > 1, the residual slacks `Q` absorb the misfit of the model rows: the constraint row is met exactly, `nrmse` of the augmented system is 0, and `nrmse_partial` of the model rows increases. The iteration stops after 3 iterations, when the NRMSE no longer changes, also for `r` = 10 (`model.r`).

### 9. Truncation of Small Singular Values: `'rcond'`

```matlab
% General problem with two nearly collinear constraint rows
% (singular values ~ 2 and 5e-7)

C      = [1 1
          1 1 + 1e-6];
b      = [2; 2.001];
% cutoff sqrt(max(size(A))*eps), 1e-4*sigma_max
cases  = {'default', false; '1e-4   ', 1e-4};
for q = 1:2
    model = clsp('C', C, 'b', b, 'rcond', cases{q, 2});
    fprintf('rcond = %s: rank = %d, sv_discarded = %s, x = %s\n', ...
            cases{q, 1}, model.rank, mat2str(model.sv_discarded(:)', 6), ...
            mat2str(round(model.x(:)', 4)));
    fprintf('  rho = %.6f, residual = %.6f, kappaA = %.4g\n', ...
            model.rho, model.residual, model.kappaA);
end
```

Output:

```text
rcond = default: rank = 2, sv_discarded = zeros(1,0), x = [-998 1000]
  rho = 0.000000, residual = 0.000000, kappaA = 4e+06
rcond = 1e-4   : rank = 1, sv_discarded = 5e-07, x = [1.0002 1.0003]
  rho = 0.000706, residual = 0.000706, kappaA = 4e+06
```

With the default cutoff, the small singular value 5·10⁻⁷ is kept, and the exact solution x = (−998, 1000) of the nearly singular system is returned (ρ = 0). With `'rcond', 1e-4`, the singular value is discarded (`rank` = 1, `sv_discarded`), and x ≈ (1, 1) is the minimum-norm solution of the truncated system, with ρ = 0.000706 > 0. `kappaA` is computed from `A` itself and is not affected by `rcond`.

### 10. AP (TM) with Grouped Totals and a Zero Diagonal

```matlab
% AP (TM) 4x4 with grouped totals: sums of row pairs (i = 2) and column pairs
% (j = 2)

b      = [10; 20;                                   % sums of rows 1-2 and 3-4
          % sums of columns 1-2 and 3-4
          12; 20];
model  = clsp('problem', 'ap', 'm', 4, 'p', 4, 'i', 2, 'j', 2, 'b', b);
fprintf('C rows x columns: %s\n', mat2str(model.C_idx));
disp('X hat (grouped totals, unbounded):')
disp(round(model.x, 4))

% AP (TM) 3x3 with x >= 0: a zero diagonal as soft model rows vs. exact zeros
% via bounds
b       = [10; 1; 1;                                % row sums
           10; 1; 1];                               % column sums
model_s = clsp('problem', 'ap', 'm', 3, 'p', 3, 'b', b, 'bounds', [0 Inf], ...
               'zero_diagonal', true);              % soft x_kk = 0
lohi    = repmat([0 Inf], 9, 1);
lohi([1 5 9], 2) = 0;                               % exact x_kk = 0
model_h = clsp('problem', 'ap', 'm', 3, 'p', 3, 'b', b, 'bounds', lohi);
labels  = {'zero_diagonal = true', 'bounds lo = hi = 0  '};
models  = {model_s, model_h};
for q = 1:2
    fprintf('%s:\n', labels{q});
    disp(round(models{q}.x, 4))
    fprintf('  row sums: %s column sums: %s\n', ...
            mat2str(round(sum(models{q}.x, 2)', 4)), ...
            mat2str(round(sum(models{q}.x, 1), 4)));
end
```

Output:

```text
C rows x columns: [4 16]
X hat (grouped totals, unbounded):
    0.8125    0.8125    1.8125    1.8125
    0.8125    0.8125    1.8125    1.8125
    2.0625    2.0625    3.0625    3.0625
    2.0625    2.0625    3.0625    3.0625

zero_diagonal = true:
    3.2000    2.6000    2.6000
    2.6000         0         0
    2.6000         0         0

  row sums: [8.4 2.6 2.6] column sums: [8.4 2.6 2.6]
bounds lo = hi = 0  :
         0    3.6667    3.6667
    3.6667         0         0
    3.6667         0         0

  row sums: [7.3333 3.6667 3.6667] column sums: [7.3333 3.6667 3.6667]
```

With `i` = `j` = 2, `C` consists of two row-pair sums and two column-pair sums (4 rows for 16 cells); the inconsistent totals (30 vs. 32) are fitted in least squares. In the 3 × 3 problem, `'zero_diagonal', true` adds the rows x_kk = 0 as model rows, which are traded off against the totals (x_11 = 3.2); exact zeros require bounds with lo = hi = 0 on the diagonal cells.

### 11. Reading the Results

```matlab
% CMLS (RP) with non-negative coefficients and a (soft) sum of 1, followed by
% the results

rng(11);

% sample (dataset)
k       = 25;                                       % number of observations
D       = randn(k, 3);                              % regressors ~ N(0,1)
y       = D * [0.7; 0.4; -0.1] + 0.1 * randn(k, 1);

% model
model   = clsp('problem', 'cmls', 'C', ones(1, 3), 'M', D, ...
               'b', [1; y], 'bounds', [0 Inf]);

% results
% final estimate (x part of z)
fprintf('x     : %s\n', mat2str(round(model.x(:)', 4)));
fprintf('zhat  : %s\n', mat2str(round(model.zhat(:)', 4)));   % Step 1 (bounded)
% Step 1 (unbounded), the anchor
fprintf('zhat0 : %s\n', mat2str(round(model.zhat0(:)', 4)));
% components of z at a bound
fprintf('fixed : %s at pass %s\n', mat2str(find(model.fixed)'), ...
        mat2str(model.fixed_at(model.fixed)'));
fprintf('rho = %.4f, residual = %.4f, rank = %d of %d\n', ...
        model.rho, model.residual, model.rank, size(model.A, 2));
for key = {'step1', 'rho', 'final', 'solver', 'retry', 'polish', ...
            'tol_v', 'kkt_error', 'bound_error', 'eq_error'}
    val = model.status.(key{1});
    if isempty(val),       s = '[]';
    elseif ischar(val),    s = val;
    elseif islogical(val), s = mat2str(val);
    else,                  s = sprintf('%.1e', val);
    end
    fprintf('  %-12s %s\n', key{1}, s);
end
```

Output:

```text
x     : [0.6893 0.3795 0]
zhat  : [0.6893 0.3795 0]
zhat0 : [0.6974 0.3939 -0.0838]
fixed : 3 at pass 1
rho = 0.5453, residual = 0.5453, rank = 3 of 3
  step1        converged
  rho          bvls
  final        optimal
  solver       QUADPROG
  retry        []
  polish       true
  tol_v        8.4e-05
  kkt_error    2.6e-15
  bound_error  0.0e+00
  eq_error     0.0e+00
```

| Field | Meaning |
|---|---|
| `x` | final estimate of the unknowns, the first n components of `z` (an `m` × `p` matrix for AP (TM) problems); the slacks are in `y` |
| `zhat` | Step 1 estimate; with `bounds` or `slack_sign`, a bounded least-squares minimizer on `A`_k (here equal to `x`: with full column rank, the bounded least-squares minimizer is unique, so Step 2 has no other solution to choose) |
| `zhat0` | unbounded Step 1 estimate `A`_k⁺`b`, the anchor of Step 2 (here, it violates the bound: −0.0838) |
| `fixed`, `fixed_at` | components of z in the final working set of Step 1 (fixed at a bound; a free component can also end at a bound) (a logical vector), and the pass at which they were fixed (0 = free) |
| `rho` | ‖`b` − w*‖₂, the smallest residual within the numerical range of `A` under the bounds (`NaN` if `'final', false`) |
| `residual` | ‖`b` − `A`z‖₂ of the returned z with the original `A` (equal to `rho` unless singular values were discarded) |
| `rank` | effective rank of `A`·`Z` (the rank of `A`_k), out of the number of columns of `A` |
| `status.step1` | *'converged'*, *'bvls fallback'* (`lsqlin` solved the bounded problem) or *'not converged: \<reason\>'* (the last feasible point was kept) |
| `status.rho` | source of w*: *'pinv'* (no bounds), *'bvls'* (bounds) or *'skipped'* (`'final', false`) |
| `status.final` | status of Step 2 (*'optimal'* or *'optimal_inaccurate'*, from the exit flag of `quadprog` or `linprog`; *'optimal'* for a feasible anchor), *'fallback: \<reason\>'* (z = zhat) or *'skipped'* |
| `status.solver`, `status.retry` | Step 2 solver that supplied the result (on fallback, the last solver name attempted); *'none (anchor feasible)'* for a feasible anchor or *'none (no equality rows)'* for the clipped anchor with no rows or columns. For a split model the solver names are joined by ", ". `retry` lists the reasons for retries separated by "; " (empty without a retry). |
| `status.polish` | whether the Step 2 solution was polished (on its active set for α = 1, by the exact polish for every α with a diagonal `Z`), i.e. passed the checks of every row in its own terms (`false` if not applied or rejected, e.g. for a feasible anchor; empty if Step 2 is skipped) |
| `status.tol_v` | solution-space tolerance sqrt(`tolerance`)·s_u of Step 2 (s_u: the scale of the unknowns, see [Step 2](#step-2-convex-correction)); the bounds and the rows are verified in the size of each variable and the terms of each row instead |
| `status.kkt_error` | largest column-weighted KKT violation of zhat on `A`_k (at most its componentwise tolerance on convergence; see Step 1) |
| `status.scale` | whether the columns were scaled (`'scale', true`; `kkt_error` and `eq_error` are then computed in u = D⁻¹z) |
| `status.bound_error`, `status.eq_error` | largest bound violation of the returned z, and ‖`A`_k z − w*‖₂ |

Values at the level of rounding errors (`kkt_error`, `eq_error`) differ across platforms. A fit is usable as intended if `status.step1` is *'converged'* or *'bvls fallback'* and `status.final` does not start with *'fallback'*; this is the check applied to the refits of `clsp_corr`, `clsp_ttest(model, 'simulate', true)` and `clsp_cv_alpha`.

### 12. Column Scaling: `'scale'`

```matlab
% General problem: one budget row whose columns differ in magnitude by a
% factor of 1000

C      = [1000 1];                                  % 1000*x_1 + x_2 = 1000
% (two goods priced 1000 and 1)
b      = 1000;
for sc = [false, true]
    model = clsp('C', C, 'b', b, 'scale', sc);
    x     = model.x(:)';
    fprintf(['scale = %d: x = %s, C_j*x_j = %s, residual = %.1e, ', ...
             'status.scale = %d\n'], ...
            sc, mat2str(round(x, 6)), mat2str(round(C .* x, 4)), ...
            model.residual, model.status.scale);
end

% with bounds: at most 300 units of good 2
for sc = [false, true]
    model = clsp('C', C, 'b', b, 'bounds', [0 Inf; 0 300], 'scale', sc);
    x     = model.x(:)';
    fprintf(['scale = %d, 0 <= x_2 <= 300: x = %s, C_j*x_j = %s, ', ...
             'final = %s\n'], ...
            sc, mat2str(round(x, 6)), mat2str(round(C .* x, 4)), ...
            model.status.final);
end
```

Output:

```text
scale = 0: x = [0.999999 0.001], C_j*x_j = [999.999 0.001], residual = 0.0e+00, status.scale = 0
scale = 1: x = [0.5 500], C_j*x_j = [500 500], residual = 0.0e+00, status.scale = 1
scale = 0, 0 <= x_2 <= 300: x = [0.999999 0.001], C_j*x_j = [999.999 0.001], final = optimal
scale = 1, 0 <= x_2 <= 300: x = [0.7 300], C_j*x_j = [700 300], final = optimal
```

Both estimates fit the row exactly; they differ in which of the many exact solutions is chosen. The minimum-norm solution uses almost only the column with the large coefficient, since a small x_1 already contributes a lot to the row.

With `'scale', true`, the columns of `A`·`Z` are equilibrated to unit norm and the minimum norm is taken in the scaled variables, so that the two goods contribute equally (500 each); the bounds are rescaled with the columns and enforced exactly (x_2 ≤ 300: 700 and 300). Scaling changes the estimate only where the problem leaves a choice, and it requires a diagonal (0/1) `Z`.

## User Reference

The help texts give the complete descriptions of the functions, their options, input formats and output structures: `help clsp`, `help clsp_solve`, `help clsp_corr`, `help clsp_ttest`, `help clsp_cv_alpha` and `help clsp_summary`.

For reproducibility across platforms, all CLSP implementations compute condition numbers from the singular values above a relative cutoff, `cond_tolerance` times the largest singular value.

### Estimator: `clsp` and `clsp_solve`

```matlab
model = clsp('problem', '', 'C', [], 'S', [], 'M', [], 'b', B, ...
             'm', [], 'p', [], 'i', 1, 'j', 1, 'zero_diagonal', false, ...
             'r', 1, 'Z', [], 'rcond', [], 'tolerance', [], ...
             'iteration_limit', [], 'final', [], 'alpha', [], ...
             'cond_tolerance', [], 'bounds', [], 'slack_sign', [], ...
             'scale', [], 'solver', [])
model = clsp_solve(model, 'Name', Value, ...)
```

`clsp` solves the Convex Least Squares Programming (CLSP) problem and returns the fitted model as a struct; `clsp_solve` refits an existing model with the same options. The options are name-value pairs and correspond by name to the arguments of `CLSP().solve()` in pyclsp and of `clsp()` in rclsp; `[]` keeps the default (in `clsp_solve`, the stored value of the settings that `clsp_solve` keeps, see below).

This function performs a two-step estimation:<br>
(1) a pseudoinverse-based solution using either the Moore–Penrose or Bott–Duffin inverse, optionally iterated for refinement and, if `'bounds'` or `'slack_sign'` are set, computed by bounded-variable least squares;<br>
(2) a convex-programming correction using Lasso, Ridge or Elastic Net regularization (if enabled).

The rows of `C` are least-squares rows (soft), like the rows of `M`: in an inconsistent system, the fit of the `C` rows is traded off against the fit of the `M` rows. Only `'bounds'` and the sign of the `S` slacks (`'slack_sign'`) are enforced exactly; a signed slack does not make its row a hard equality or inequality. A hard-constraint mode (`C`x + `S`y = `b`_C imposed exactly) is not implemented. See [How CLSP Works](#how-clsp-works) for the mathematical details.

**Options:**

`'problem'` : *char*, default = `''`<br>
    Structural template for matrix construction: *'ap'* or *'tm'* (allocation/tabular matrix problem), *'cmls'* or *'rp'* (constrained-model least squares, requires both `C` and `M`) or anything else (general problem with user-defined `C` and/or `M`). The type is recognized by a substring of the lower-cased string.

`'C'`, `'S'`, `'M'` : *numeric matrix* or `[]`<br>
    Blocks of the design matrix `A` = [`C` | `S`; `M` | `Q`]. For AP, `C` is constructed automatically and known values are specified in `M`; a supplied `C` with `m`·`p` columns is appended below the row and column sums. A scalar `C` or `M` is read as a 1 × 1 matrix.

`'b'` : *numeric vector*<br>
    Right-hand side, one entry per row of `A` (for AP: the row sums, the column sums, the rows of a supplied `C` and the rows of `M`; the zeros of `zero_diagonal` are appended automatically). Required for a new specification; in a refit, a new `b` replaces the stored one.

`'m'`, `'p'` : *integer* or `[]`<br>
    Dimensions of X ∈ ℝ^{m×p}, relevant for AP. `x` is the row-major vectorization of X and is returned as an `m` × `p` matrix. In other problems, they only set the shape of `x`: `m`·`p` (or `m` or `p` alone, a divisor) must match the number of columns of `C` and `M`, and both must be positive whole numbers (else an `mclsp:input` error).

`'i'`, `'j'` : *integer*, default = *1*<br>
    Grouping sizes for row and column sum constraints in AP (each row-sum row covers `i` consecutive rows of X, each column-sum row covers `j` consecutive columns; `m` and `p` must be divisible by `i` and `j`).

`'zero_diagonal'` : *logical*, default = `false`<br>
    If `true`, adds model rows x_kk = 0 for the diagonal of X in AP (least-squares rows, appended to `M` and `b`_M in this order; no row is merged or removed, so a known diagonal cell in `M` and its row x_kk = 0 are both fitted). For an exact zero, use `bounds` with lo = hi = 0 for these cells.

`'r'` : *integer*, default = *1*<br>
    Number of refinement iterations for the pseudoinverse-based estimator (≥ 1; used only if `M` rows are present). When `r` > 1, the slack block `Q` is set to diag(−sign(e_M)), where e_M = `b`_M − `M`x is the model-row residual, whose entries with |e_i| ≤ `tolerance`·(|`b`_M| + |`M`|·|x|)_i, within the tolerance of the row's own terms, are treated as exact zeros (see [Residual-Sign Refinement](#residual-sign-refinement-r--1)).

`'Z'` : *numeric matrix* or `[]`<br>
    A symmetric idempotent matrix (projector) defining the subspace for Bott–Duffin pseudoinversion, of size (n + s) × (n + s). If `[]`, the identity matrix is used (Moore–Penrose). With `bounds`, `slack_sign` or `scale`, `Z` must be diagonal (0/1).

`'rcond'` : *numeric*, *logical* or `[]`, default = `[]`<br>
    Relative cutoff on the singular values of `A`·`Z` that defines `A`_k, used in the first step, for w* and ρ and in the constraint of the second step. `false` (the initial value, used when `[]`): sqrt(max(m, n)·eps), m the rows of `A` that are not exactly zero and n its columns; `true`: `tolerance`; a number: the given cutoff, finite and in [0, 1) (`NaN`, `Inf`, a negative value or a value ≥ 1, which would discard every singular value, raise an `mclsp:input` error).

`'tolerance'` : *numeric* or `[]`, default = `[]` (sqrt(eps))<br>
    Convergence tolerance for the NRMSE change between refinement iterations. It also scales the rounding threshold for e_M, the bound and KKT tolerances of the bounded first step, the check of `Z`, the tie threshold of `clsp_cv_alpha` and the verification tolerances of the second step (in the terms of each row and the size of each variable; tol_v = sqrt(`tolerance`)·s_u in the solution space). It must be a finite positive number (else an `mclsp:input` error).

`'iteration_limit'` : *integer* or `[]`, default = `[]` (*50*)<br>
    Limit of the refinement loop (`r` > 1), which stops as soon as the number of iterations exceeds `iteration_limit`; with `bounds` or `slack_sign`, also the maximum number of passes of the bounded first step (in each refinement iteration), after which the `lsqlin` fallback is used. A positive whole number; values above 2^31 − 1 are stored as 2^31 − 1, i.e. no practical limit.

`'final'` : *logical* or `[]`, default = `[]` (`true`)<br>
    If `true`, the convex program of the second step is solved (see [Step 2](#step-2-convex-correction)): `z` minimizes a weighted L1/L2 norm around `zhat0` subject to `A`_k`z` = w* and to `bounds` and `slack_sign`; a feasible anchor is returned without a solver; otherwise the solver solution is verified row by row, retried, its variables that a row holds at a bound are set to it, and it is polished (α = 1 on its active set; every α with a diagonal `Z` exactly). On failure, `z` = `zhat` is returned with a warning; a successful retry issues no warning and is recorded in `status.retry`.

`'alpha'` : *numeric* or `[]`, default = `[]` (*1*)<br>
    Regularization parameter (weight) of the second step, a single value in [0, 1]: α = 0 Lasso (L1 norm), α = 1 Tikhonov regularization/Ridge (L2 norm), 0 < α < 1 Elastic Net, whose effect depends on the units of x (see [Limitations](#limitations)).<br>
    A vector raises an `mclsp:input` error (mclsp has no selection of α by NRMSE, which pyclsp removed in 5.0.0, since all α attain the same residual; use `clsp_cv_alpha`), as do `NaN`, `Inf`, non-numeric and out-of-range values. The endpoints are exact (no rounding to 0 or 1). `alpha` is not used if `final` is `false`.

`'cond_tolerance'` : *numeric* or `[]`, default = `[]` (*1e-14*)<br>
    Relative singular-value cutoff of the condition numbers `kappaC`, `kappaB` and `kappaA` (not `rcond`), a finite number in [0, 1); it is stored and reused by the diagnostic refits.

`'bounds'` : `[]`, *[lo hi]* or *an n × 2 matrix*, default = `[]`<br>
    Bounds on the variables `x`, enforced in the first step by bounded-variable least squares on `A`_k (see [Bounds and Signed Slacks](#bounds-and-signed-slacks-bounded-variable-least-squares)) and imposed as constraints in the second step.<br>
    One of: `[]` (no bounds); `[lo hi]` (the same bounds for all `x`); an n × 2 matrix with one row per variable (one pair per `x` variable, i.e. per column shared by `C` and `M`). ±`Inf` denotes an unbounded side, and `[-Inf Inf]` gives the same results as no bounds; lo ≤ hi is required, and `NaN`, a complex endpoint ("bounds must be real, not complex."), lo = `Inf` or hi = `-Inf` (no finite value) are rejected.<br>
    The bounds apply to x only (the slacks are restricted by `slack_sign`) and require a diagonal (0/1) `Z`. The coordinates excluded by `Z` (`Z`_jj = 0) are 0 in the first step, so their bounds must admit 0 (lo ≤ 0 ≤ hi), otherwise an `mclsp:input` error is raised.

`'slack_sign'` : *logical* or `[]`, default = `[]` (`false`)<br>
    If `true`, the slack variables of the `S` block must be ≥ 0, i.e. S_ii = +1 encodes ≤ and S_ii = −1 encodes ≥ (enforced in the same way as `bounds`, requiring a diagonal (0/1) `Z`). The constraint rows remain least-squares rows, fitted exactly on their feasible side and in least squares on their infeasible side (see Example 3). The residual slacks (`Q`) are never constrained.

`'scale'` : *logical* or `[]`, default = `[]` (`false`)<br>
    If `true`, the columns of `A`·`Z` are equilibrated: both steps are solved for `A`·`Z`·D with D = diag(1/‖(`A`·`Z`)_j‖₂) (1 for zero columns) in the variables u = D⁻¹`z` (with the bounds divided accordingly), and `z` = D·u is returned.<br>
    `rcond`, `rank` and `sv_discarded` then refer to the singular values of `A`·`Z`·D, and the minimum-norm selection (`zhat0`, Step 2 with α = 1) and the Step 2 norms are taken in u, i.e. in ‖D⁻¹`z`‖₂, so that the estimate of an underdetermined problem can differ from the unscaled one. Requires a diagonal (0/1) `Z`. The setting is stored and used by the diagnostic refits. See [Limitations](#limitations).

`'solver'` : character row vector, string scalar or `[]`, default = `[]`<br>
    The solver of the second step (case-insensitive): *'quadprog'* (every α), *'linprog'* (α = 0) or *'dual newton'* (α = 1, the exact dual semismooth Newton method of mclspl2, which needs no toolbox); by default `linprog` for α = 0 (retried with `quadprog`) and `quadprog` for α > 0 (retried with the dual Newton method at α = 1 and with the tolerances 10⁻⁸ for 0 < α < 1). A given solver disables the retry with another solver (a given `quadprog` is still retried with the tolerances 10⁻⁸). The solver is stored in `solver_args` and reused by the refits of `clsp_corr`, `clsp_ttest` and `clsp_cv_alpha` at every α at which it applies.<br>
    If a solver is needed and the name is unknown, the fit issues `mclsp:warn` and returns `z = zhat`. `solver_args.solver` and `status.solver` record the requested name in upper case. `status.final` gives the fallback reason, `status.retry` is empty and `status.polish` is `false`. A skipped Step 2 or a feasible anchor does not try the name. A non-text value other than `[]`, a missing string or multiple names raise `mclsp:input`.<br>
    `quadprog` and `linprog` (and the `lsqlin` fallback of Step 1) require the Optimization Toolbox; without it, use α = 1 with *'dual newton'* or the toolbox-free [mclspl2](https://github.com/econcz/mclspl2).

In `clsp_solve`, without `'C'`, `'M'` and (`'m'`, `'p'`), the stored specification (`A_base`, i.e. `A` without `Q`) is reused, with a new `'b'` if given. The settings `final`, `rcond`, `tolerance`, `iteration_limit`, `Z`, `bounds`, `slack_sign` and `scale` keep their stored values if they are not given; `r`, `alpha`, `cond_tolerance` and `solver` return to their defaults (1, 1, 1e-14 and the default solvers).

The settings (with `cond_tolerance`, the solver in `solver_args` and the requested `r_max`) and the fit specification (`problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal`, stored in `spec`) are kept in the model. The refits of `clsp_corr`, `clsp_ttest` with `'simulate'` and `clsp_cv_alpha` pass them explicitly.

**Errors and warnings:**<br>
An error with the identifier `mclsp:input` is raised for malformed or inconsistent inputs (see [Errors](#errors-mclspinput)), including complex or non-numeric data, malformed `'bounds'`, unknown options and flags that are not a single `true`/`false`. A warning with the identifier `mclsp:warn` is issued if the bounded first step does not converge (a cycle at a point that fails the KKT verification, `'iteration_limit'` or a failed KKT verification; the `lsqlin` fallback is then used), if the rows of a connected block of `A` differ in scale by more than 10¹² or if the second step falls back to `zhat`.

### The Model Struct

The model returned by `clsp` is a struct; its fields have the names of the attributes of the pyclsp class:

| Field | Content |
|---|---|
| `A`, `A_base` | design matrix [`C` `S` 0; `M` 0 `Q`], where `Q` is empty (`r` = 1) or diag(−sign(e_M)) (`r` > 1), and the same matrix without `Q`, from which every refit starts |
| `spec` | inputs of the fit specification (a struct): `problem`, `C`, `S`, `M`, `m`, `p`, `i`, `j`, `zero_diagonal` |
| `C_idx`, `S_idx` | size [rows columns] of the `C` block, and the column range [first last] (1-based) of the `S` block in `A` (empty if last < first) |
| `b`, `Z` | right-hand side and projector |
| `rcond`, `tolerance`, `iteration_limit`, `final`, `alpha`, `cond_tolerance`, `bounds`, `slack_sign`, `scale` | settings of the fit (`bounds` as supplied; `cond_tolerance` `[]` for 1e-14) |
| `solver_args` | the solver of the fit (`struct('solver', 'QUADPROG')` etc., upper-cased; `struct()` if none was given), reused by the diagnostic refits at every α at which it applies (pyclsp: `solver_kwargs`) |
| `x_lb`, `x_ub` | normalized lower and upper bounds on `x` (−`Inf`/`Inf` if unbounded) |
| `zhat`, `zhat0` | first-step estimate and the unbounded first-step estimate `A`_k⁺`b` (for the final `Q` if `r` > 1), the anchor of the second step |
| `r`, `r_max` | number of refinement iterations performed and requested |
| `rank`, `sv_discarded` | effective rank of `A`·`Z` (of `A`·`Z`·D with `'scale', true`; of a model split into blocks, the sum over the blocks) and the singular values at or below the cutoff, padded with zeros to min(m, n) − `rank` values (m × n the size of `A`·`Z`; empty if `rank` = min(m, n)) |
| `fixed`, `fixed_at` | logical vector over `z` of the components in the final working set of the first step (fixed at a bound; a free component can also end at a bound), and the first-step pass at which each was fixed (0 = free) |
| `z`, `x`, `y` | final solution (equal to `zhat` if Step 2 is skipped or falls back; applied per block in a split model), its variable part (`m` × `p` matrix or column vector) and its slack part (the `S` slacks followed by the residual slacks of `Q`) |
| `rho` | smallest residual norm ‖`b` − w*‖₂ of the retained system `A`_k under the bounds, i.e. within the numerical range of `A` (`NaN` if `'final', false`; an exact zero row adds b_i² to ρ²), computed without overflow or underflow |
| `residual` | ‖`b` − `A``z`‖₂ of the returned `z` with the original `A` (range-safe, like `eq_error`, the NRMSE, the partial R² and the bands) |
| `status` | struct: `step1`, `rho`, `final`, `solver`, `retry`, `polish`, `tol_v`, `kkt_error`, `scale`, `bound_error`, `eq_error` (see Example 11; `solver` and `retry` are empty, `polish` is `[]` and `tol_v` and `eq_error` are `NaN` if the second step is skipped; of a model split into blocks, combined as in [Connected Blocks](#connected-blocks-and-row-scales)) |
| `kappaC`, `kappaB`, `kappaA` | spectral κ() of C_canon, of `A`·C_canon⁺ and of `A` |
| `nrmse`, `nrmse_partial`, `r2_partial` | NRMSE of the full system, NRMSE and R² of the `M` block (`NaN` without `M` rows) |
| `z_lower`, `z_upper`, `x_lower`, `x_upper`, `y_lower`, `y_upper` | heuristic condition-weighted sensitivity bands, `z` ∓ \|`z`\|·κ(`A`)·‖`b` − `A``z`‖₂ / ‖`b`‖₂; no statistical coverage is implied |
| `seed` | random seed of the Monte Carlo and bootstrap diagnostics (*123456789*), with which MATLAB's `rng` is seeded for every call |
| `rmsa`, `rmsa_i`, …, `rmsa_failures`, `nrmse_ttest`, `nrmse_ttest_failures`, `cv_alpha_result` | results of the diagnostics, stored in the model returned by `clsp_corr`, `clsp_ttest` and `clsp_cv_alpha` (cleared by a fit) |

### Correlogram: `clsp_corr`

```matlab
[res, model] = clsp_corr(model, 'reset', false, 'threshold', 0)
```

Computes the structural correlogram of the CLSP constraint part: a row-deletion sensitivity analysis on the canonical constraint matrix [`C` | `S`], denoted as *C_canon*, which evaluates the marginal effect of each constraint row on numerical stability, angular alignment and estimator sensitivity.

For each row i of C_canon, it computes the Root Mean Square Alignment RMSA_i with all other rows. Deleting the row gives the changes in the condition numbers κ(`C`), κ(`B`) and κ(`A`) as well as the changes in `nrmse` and in the norms of `zhat`, `z` and `x`. Each deletion is followed by a refit with the fitted settings (`final`, `alpha`, `r`, `rcond`, `cond_tolerance`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`) and the solver of the fit (`solver_args`), i.e. k refits for k constraint rows. The row norms and the norms of `zhat`, `z` and `x` are range-safe.

Warnings of the individual refits are silenced; the refits whose first step did not converge or whose second step fell back to `zhat` are counted and reported by one summary warning with their count and reasons.

The values are stored in the returned `model` and reused unless `'reset'` is `true` or the model was refitted. `'threshold'` (a finite number) limits the output to the constraints with RMSA_i >= `threshold`; with 0, every row with a defined RMSA_i is returned (none if k = 1, where RMSA_i is `NaN`).

**Returns** a struct `res`: `constraint` (1-based indices), `rmsa_i`, `rmsa_dkappaC`, `rmsa_dkappaB`, `rmsa_dkappaA`, `rmsa_dnrmse`, `rmsa_dzhat`, `rmsa_dz`, `rmsa_dx` (per-row values), `rmsa` (total RMSA) and `failures` (number of failed refits), and the `model` with these values stored (MATLAB structs are values: keep the second output to keep them).

### t-Test: `clsp_ttest`

```matlab
[res, model] = clsp_ttest(model, 'sample_size', 50, 'seed', [], ...
                          'distribution', 'normal', 'partial', false, ...
                          'simulate', false)
```

Performs bootstrap or Monte Carlo t-tests on the NRMSE statistic: it either (a) resamples residuals via a nonparametric bootstrap to generate an empirical NRMSE sample, or (b) produces synthetic right-hand side vectors `b` from a given distribution and re-estimates the model with the fitted settings. It then runs a one-sample t-test of whether the mean of the resampled or simulated NRMSE values equals the observed NRMSE (see [Diagnostics](#diagnostics)).

`'sample_size'` is the size of the sample under H₀ (a whole number >= 2). `'seed'` overrides the stored seed (*123456789*); the generator is seeded with `rng(seed)` for every call and its previous state is restored afterward. `'distribution'` is used only if `'simulate'` is `true`: one of *'normal'* (default), *'uniform'* (on (−1, 1)) and *'laplace'* (standard, scale 1).

With `'partial', true`, the test is run on the partial NRMSE: during simulation, the C-block entries are preserved and the M-block entries are simulated; the bootstrap resamples the model-row residual e_M = `b`_M − `M`x. Without `M` rows, a warning is issued and the full NRMSE is used. The sample is stored in `model.nrmse_ttest`.

The simulation refits with the fitted settings, `cond_tolerance` included, and the solver of the fit.

**Returns** a struct `res`: `p_one_left` (the left-tail p-value P(T ≤ t), T ~ t(B − 1), small if nrmse < null mean), `p_one_right` (the right-tail p-value P(T ≥ t), small if nrmse > null mean, computed from the upper tail), `p_two_sided` (2·P(T ≥ |t|)), `nrmse` (observed value), `mean_null`, `std_null` and `failures` (number of failed refits, 0 for the bootstrap), and the `model` with the sample stored. The p-values are `NaN` (with one warning) if the observed NRMSE or the null sample is not finite (sd(`b`) = 0, or sd(`b`_M) = 0 for `'partial', true`; `mean_null` and `std_null` are then `NaN` for a non-finite null sample) or if the null sample has zero variance. An `mclsp:input` error is raised for an invalid `'sample_size'` or `'distribution'`.

### Cross-Validation: `clsp_cv_alpha`

```matlab
[res, model] = clsp_cv_alpha(model, 'alphas', [0 0.25 0.5 0.75 1], ...
                             'folds', 5, 'seed', [], 'refit', false)
```

Selects α for the second step by K-fold cross-validation over the `M` rows (see [Choosing α by Cross-Validation](#choosing-α-by-cross-validation)). For each fold and each candidate α, the model is refitted without the held-out rows with the fitted settings (`final`, `r`, `rcond`, `cond_tolerance`, `Z`, `tolerance`, `iteration_limit`, `bounds`, `slack_sign`, `scale`) and the solver of the fit (`solver_args`; `'linprog'` only at α = 0, `'dual newton'` only at α = 1), `b`_M of the held-out rows is predicted by `M`x, and the root mean squared prediction error (RMSE, range-safe) is recorded (`numel(alphas)`·`folds` refits).

`'alphas'` is a vector of values in [0, 1]. The candidates between 0 and 1 are comparable only for the units of the fitted data (see [Limitations](#limitations)).

Every fold fit is checked, a failed one of α = 1 or α = 0 is retried once with the other solver (the dual Newton method for α = 1, `quadprog` for α = 0, unless the failed fit already used it) and an α with a failed fold is invalid. `'seed'` is handled as in `clsp_ttest`. If `'refit'` is `true` and the result is informative, the returned model is refitted with the best α by `clsp_solve` with the fitted settings (the stored `final`, `r` and `cond_tolerance` and the solver of the fit, if it applies at that α).

**Returns** a struct `res` (also stored in `model.cv_alpha_result`): `alpha` (candidates), `cv_rmse_mean` and `cv_rmse_sd` (mean and standard deviation of the RMSE over the folds for each α, `NaN` if no refit was made or α is invalid), `best` (the largest valid α if its mean RMSE lies within the tie tolerance of the smallest one, else the α with the smallest mean RMSE; 1 if the result is not informative; `NaN` if no α or α = 1 is invalid), `informative`, `reason` and `valid` (whether all folds of each α are valid).

The struct also holds `failures` (struct array of the failed fold fits, `alpha`, `fold`, `reason`, folds 1-based) and `fits` (struct array of all fold fits, `alpha`, `fold`, `solver`, `retry`, `valid`). The second output is the updated `model`. An `mclsp:input` error is raised for a model that is not fitted, invalid `'alphas'` or invalid `'folds'`.

### Summary: `clsp_summary`

```matlab
clsp_summary(model)
s = clsp_summary(model)
```

Without an output, `clsp_summary` prints the tables of Examples 1 and 5 (*Estimator Configuration*, *Numerical Stability* and *Goodness of Fit*), including *Bounds (x)*, *Slack sign (S >= 0)*, *Column scaling*, *Fixed variables* and `rank`, and the RMSA block after `clsp_corr`.

With an output, it returns these values as a struct instead: `inverse` (*'Bott-Duffin'* or *'Moore-Penrose'*), `r`, `r_max`, `tolerance`, `final`, `alpha`, `x_bounds` (*'none'*, *'[lo, hi]'* or the ranges of the lower and upper bounds), `slack_sign`, `scale`, `n_fixed` (number of components of z in the final working set of the first step), `kappaC`, `kappaB`, `kappaA`, `rank`, `rho`, `residual`, `status`, `rmsa`, the RMSA values and the bands reduced to min, max, mean and sd, `r2_partial`, `nrmse`, `nrmse_partial` and `seed`.

### Errors and Warnings: `mclsp:input`, `mclsp:warn`

Invalid inputs raise an error with the identifier `mclsp:input` (the counterpart of pyclsp's *CLSPError* and rclsp's `clspError`), which can be caught selectively with `try … catch err, if ~strcmp(err.identifier, 'mclsp:input'), rethrow(err); end, … end`. A numerical step that does not reach its target issues a warning with the identifier `mclsp:warn` (see [Warnings and Troubleshooting](#warnings-and-troubleshooting)).

## Warnings and Troubleshooting

mclsp reports problems in two ways. Invalid inputs raise an error with the identifier `mclsp:input`. A numerical step that does not reach its target issues a warning with the identifier `mclsp:warn`, and the result is still returned: the fallback is recorded in `model.status` (see Example 11), which is the reliable way to check a fit programmatically. `warning('off', 'mclsp:warn')` silences these warnings, and `warning('error', 'mclsp:warn')` turns them into errors. `clsp_corr`, `clsp_ttest` with `'simulate'` and `clsp_cv_alpha` silence the warnings of their individual refits and issue one summary warning instead.

### Warnings of `clsp` and `clsp_solve`

| Warning | Meaning | What to do |
|---|---|---|
| Bounded least-squares active set did not converge (*reason*); using lsqlin BVLS | The bounded Step 1 cycled at a point that failed KKT verification (*cycle*), reached `'iteration_limit'` passes (*iteration_limit*) or ended with a *KKT error …, … times its componentwise tolerance*. `lsqlin` (Optimization Toolbox) solved the same problem and passed the same verification; `status.step1` = *'bvls fallback'*. | Usually nothing: the result is a verified bounded least-squares solution. If it occurs often, check the scaling of the columns (`'scale', true`, see [Limitations](#limitations)) or, for *iteration_limit*, increase `'iteration_limit'`. |
| Bounded least-squares active set did not converge (*reason*; lsqlin BVLS: *error*); the last feasible estimate is kept | Both methods failed (or `lsqlin` is not available, e.g. without the Optimization Toolbox). zhat is the last feasible point of the active-set method: it satisfies the bounds but is not a verified minimizer; `status.step1` = *'not converged: \<reason\>'*, and `status.kkt_error` gives its KKT violation. Step 2 is still run, but its target w* is then not the bounded least-squares fit. | Do not use the estimate as a least-squares solution. Equilibrate the columns with `'scale', true` (or rescale the columns of `C`, `S` and `M` and the bounds yourself), or discard near-null directions with a larger `'rcond'` (Example 9). |
| the rows of a connected block of A differ in scale by a factor of … (> 1e+12): its small rows are met only to the rounding of its large ones, and their fit may be inaccurate | In a connected block of `A`_k, the row scales (\|`A`\|·\|zhat\| + \|`b`\|)_i differ by more than the supported range, 10¹² ([Connected Blocks](#connected-blocks-and-row-scales)): the SVD, the least-squares solves and the solvers meet the small rows only to about eps times the large ones. The result is still returned, also as *'optimal'* with `status.polish` `true`. | Check the small rows of the block (`b - A*z`). Measure the large and the small quantities in units closer to each other, or model them as separate blocks (no unknown in common), which are solved apart. |
| Step 2 failed (*reason*); falling back to zhat | `status.final` is *'fallback: \<reason\>'*. *SolverError* includes an unknown solver name or an unavailable toolbox solver. Other reasons include an unacceptable solver status, a bound violation, an unmet row, excessive error in the units of z or an objective worse than zhat's. With default solvers the warning follows the retries. `residual` measures the returned fit. | Step 1 still supplies its (bounded) least-squares estimate. Check `status.solver` and the reason. For numerical failures try `'scale', true` or another solver: *'quadprog'*, *'linprog'* at α = 0 or the toolbox-free *'dual newton'* at α = 1. |

With sd(`b`) = 0, `clsp` issues no warning: NRMSE is `Inf`, R² is `NaN`, and for `'r'` > 1 the iteration stops after the second iteration. The messages of the toolbox solvers are not passed on: an *'optimal_inaccurate'* solution is accepted only if it passes the verification.

### Warnings of the Diagnostics

| Warning | Meaning | What to do |
|---|---|---|
| corr(): *N* of *k* refits failed (*reasons*) | *N* of the *k* row-deletion refits had a Step 1 that did not converge (*step1: …*) or a Step 2 fallback (*final: …*); counted in `model.rmsa_failures`. Their values are still included in the correlogram. | Interpret the affected rows with care; the causes are those of the `clsp` warnings above. |
| ttest(): *N* of *S* refits failed (*reasons*) | The same for the refits of `clsp_ttest(model, 'simulate', true)`; counted in `failures` of the result. Their NRMSE values are still included in the null sample. | As above. |
| No M-block present in A; falling back to full NRMSE t-test. | `'partial', true` for a model without model rows. | Use `'partial', false`. |
| The NRMSE is not finite (sd(b) = 0); p-values are undefined (nan). | The observed NRMSE or a value of the null sample is `Inf`, i.e. sd(`b`) = 0 (sd(`b`_M) = 0 for `'partial', true`); the p-values are `NaN`, and so are `mean_null` and `std_null` if the null sample is not finite. | Expected for a constant right-hand side; use `residual` instead of the normalized statistics. |
| The null NRMSE sample has zero variance; p-values are undefined (nan). | All values of the (finite) null sample are equal, e.g. for an exact fit, so no t-statistic exists. | Check the model; no test is possible. |
| cv_alpha(): alpha = [*…*] invalid, *N* failed fold fits (*reasons*) | Fold fits that failed also after the retry with the other solver; these α are excluded from the selection (`valid`, `failures`). Without the Optimization Toolbox, every α < 1 is invalid. | Inspect `failures`; the causes are those of the `clsp` warnings above. |
| cv_alpha() is not informative (*reason*); best = *…* | *reason* is one of *no M rows*, *fewer M rows (l) than folds (K)*, *final is False, alpha is not used*, *no bounds or slack signs and a diagonal Z, Step 2 returns zhat for every alpha* (no refits are made in these four cases), *no valid alpha*, *one valid alpha* or *all alpha give the same predictions*. `best` is 1 (`NaN` if no α or α = 1 itself is invalid) and `informative` is `false`. | Expected when α cannot change the estimate: keep α = 1. Otherwise, reduce `'folds'` or inspect `failures`. |

### Errors (`mclsp:input`)

| Message | Cause and remedy |
|---|---|
| Right-hand side vector b must be provided. | `'b'` is missing in a fit with new `'C'`, `'M'` or (`'m'`, `'p'`). |
| At least one of C, M, m or p must be provided. / At least one of C or M must be provided. | No specification is given and none is stored (a first fit needs `'C'` and/or `'M'` or `'m'` and `'p'` for AP (TM)). |
| Both m and p must be specified. | An AP (TM) problem without `'m'` or `'p'`; note that any `'problem'` string containing *'ap'* or *'tm'* selects AP (TM). |
| m = … must be divisible by i = …. / p = … must be divisible by j = …. | Group sizes that do not divide the dimensions of X. |
| m must be a positive whole number. (likewise `p`, `i`, `j`) | A dimension or group size that is not a real, finite, positive whole number (e.g. 2.9, 0, `NaN`, `true`). |
| C must have … columns. | A `'C'` supplied to an AP (TM) problem must have `m`·`p` columns. |
| Both C and M must be provided. | A CMLS (RP) problem requires both blocks. |
| C and S must have the same number of rows: …. / C and M must have the same number of columns: …. | Non-conformable blocks. |
| m = … and p = … do not match the … columns of C and M (x is m x p). | In a general problem, `m`·`p` (or `m` or `p` alone, a divisor) must equal the number of columns. |
| The matrix A and vector b must have the same number of rows: …. | `'b'` must have one entry per row of `A`: the constraint rows (for AP (TM), the totals and then the rows of a supplied `'C'`), then the model rows (the zeros of `'zero_diagonal'` are appended automatically). |
| b must have … rows (C and M; the … zero-diagonal rows are appended), got …. | With `zero_diagonal`, `b` holds the rows of `C` and `M` only, and the zeros are appended; a surplus entry was dropped without notice. |
| C, S, M, Q and b must be finite (no NaN or inf). / C, S, M, b and Z must be finite (no NaN or inf). | Non-finite entries in the blocks, in `'b'` or in `'Z'`; they are rejected before the SVD. |
| C must be a real numeric matrix. / C must have at most 2 dimensions. (likewise `S`, `M`, `Z`) / b must be a real numeric vector. / b must have at most 1 dimension, got 2. | Inputs must be real numeric arrays (logical arrays are read as 0/1, sparse ones as dense); a scalar `'C'` or `'M'` is a 1 × 1 matrix and a scalar `'b'` a vector of length 1. Complex, non-numeric (e.g. `char`, `cell`, `struct`) or higher-dimensional inputs and a matrix as `'b'` are rejected. |
| solver must be [] or a single solver name. / solver 'linprog' requires alpha = 0. / solver 'dual newton' requires alpha = 1. | The solver option is malformed or a known solver is incompatible with the requested α. An unknown name follows the Step 2 warning and fallback path if a solver is needed. |
| problem must be a string. | A `'problem'` that is not a character vector or string. |
| Number of refinement iterations r must be >= 1. | Invalid `'r'`. |
| iteration_limit must be a positive whole number. | An `'iteration_limit'` that is not a finite whole number >= 1. |
| corr() requires a fitted model. / ttest() requires a fitted model. / cv_alpha() requires a fitted model. / clsp_solve() requires a CLSP model. | A diagnostic or a refit called with a struct that is not a fitted model of `clsp`. |
| Matrix Z must be symmetric, idempotent and match the number of columns in A: …. | `'Z'` acts on all columns of `A` (x and the slacks of `S`), so it is (n + s) × (n + s). The message gives the expected and the actual shape, or says that a `Z` of the right shape is not symmetric and idempotent (within `tolerance`). |
| bounds must be empty, a [lo hi] pair or an … x 2 (or 1 x 2) matrix of [lo hi] pairs with lo <= hi. / bounds must be real, not complex. | Malformed `'bounds'`, `NaN`, lo > hi, lo = `Inf` or hi = `-Inf` (no finite value) or a complex endpoint (also with a zero imaginary part). |
| bounds require a diagonal (0/1) Z. / scale requires a diagonal (0/1) Z. | `'bounds'`, `'slack_sign'` or `'scale'` combined with a non-diagonal `'Z'`. |
| bounds conflict with Z: a coordinate excluded by Z (Z_jj = 0) is 0, but its bounds exclude 0. | A coordinate excluded by `'Z'` must admit 0. |
| alpha must be a single value in [0, 1]; selection by NRMSE was removed in 5.0.0 - use clsp_cv_alpha. / alpha must be a single value in [0, 1], got …. | A vector of α, or a non-numeric, non-finite or out-of-range α (the message refers to pyclsp 5.0.0). |
| rcond must be empty, true, false or a finite number in [0, 1). / tolerance must be a finite positive number. / cond_tolerance must be empty or a finite number in [0, 1). | An invalid cutoff (e.g. `NaN`, which would discard every singular value) or tolerance. |
| … must be empty, true or false. / … must be true or false, got …. | A flag (`'final'`, `'slack_sign'`, `'scale'`, `'zero_diagonal'`, `'partial'`, `'simulate'`, `'reset'`, `'refit'`) that is not a single logical or 0/1. |
| clsp: options must be name-value pairs. / clsp: unknown option '…'. / clsp: option names must be strings. | Malformed name-value arguments (the prefix names the function). |
| seed must be empty or an integer in [0, 2^32 - 1], got …. | A `'seed'` of the diagnostics outside the range of MATLAB's `rng`. |
| Pseudoinverse estimate zhat failed. / Pseudoinverse estimate zhat failed: SVD did not converge. | The Step 1 estimate is not finite (e.g. by overflow for extremely large entries), or the SVD failed. |
| sample_size must be an integer >= 2, got …. / Unsupported distribution: …. | Invalid arguments of `clsp_ttest`. |
| alphas must be a sequence of values in [0, 1], got …. / folds must be an integer >= 2, got …. | Invalid arguments of `clsp_cv_alpha`. |
| threshold must be a finite number. | A `'threshold'` of `clsp_corr` that is not a finite real number. |

## Limitations

- **Soft constraint rows.** The rows of `C` are least-squares rows like those of `M`: in an inconsistent system, they are traded off against the model rows and are not met exactly (Examples 1, 5 and 10). A hard-constraint mode is not implemented; an individual row is met exactly only if the fit allows it.
  - Exact restrictions are available only as `bounds` on x (box and sign restrictions, lo = hi to fix a value, Examples 2 and 10).
  - A large row weight approximates a linear restriction at the cost of a larger κ(`A`) (Example 3), and `r` > 1 meets the constraint rows exactly only under the conditions stated in [Residual-Sign Refinement](#residual-sign-refinement-r--1), by changing the estimator (Example 8).
- **Signed slacks are not hard inequalities.** `'slack_sign', true` restricts the sign of the slacks of `S`, so that an inequality row is free on its feasible side; on its infeasible side, it remains a least-squares row (Example 3).
- **Step 2 needs active bounds.** Without active `bounds` or `slack_sign` and with a diagonal `Z` (in particular `Z` = I), Step 2 returns zhat for every α (the feasible anchor, without a solver), for consistent and inconsistent systems alike; α and `clsp_cv_alpha` then have no effect (Example 6).
- **Numerical range.** All steps use `A`_k, so ρ, `rank` and the estimate depend on the cutoff `rcond`: a discarded singular value is treated as exactly zero, even if the full system has an exact solution, and ρ is the smallest residual only within the numerical range of `A`; ρ = 0 means feasibility within the numerical rank (Example 9).
  - `kappaA` and the sensitivity bands are computed from `A` itself. The default cutoff sqrt(max(size(`A`))·eps) grows with the number of rows, so duplicating rows can discard a direction near the cutoff: `C` = diag(1, 2.5·10⁻⁸) with `b` = (1, 1) gives x = (1, 4·10⁷), but the same rows stacked twice give (1, 0).
  - Pass a numeric `rcond` to compare fits of different sizes on the same numerical range.
- **Rows of very different scales.** Blocks of `A` with no unknown in common are solved apart when their scales differ by more than 10⁶, but within a connected block the rows are met to their own terms only while their scales (|`A`|·|zhat| + |`b`|)_i differ by at most 10¹² ([Connected Blocks](#connected-blocks-and-row-scales)). Beyond that, a warning is issued, and small rows (e.g. totals of 1 in a table with totals of 10¹⁴) may be inaccurate although the status is *'optimal'* and `status.polish` is `true`. Within the range, a variable whose own rows differ in scale by more than about 10⁵ can still stop short of its minimizer in Step 1 (see the KKT tolerances in [Step 1](#step-1-pseudoinverse-estimate)), and the rounding of the large rows (about eps·max|`b`|) can move small cells by that amount between implementations.
- **Ill-conditioning is reported, not removed.** A singular value above the cutoff is kept, and the estimate inherits its sensitivity: for `M` = diag(1, 10⁻⁶), changing b₂ from 10⁻⁶ to 2·10⁻⁶ changes x₂ from 1 to 2. `'rcond', 1e-5` discards that direction (x₂ = 0 in both cases) at the cost of a larger residual. Step 2 selects among solutions with the same fit and does not regularize this sensitivity away; `kappaA` and the sensitivity bands show it.
- **Which minimizer.** With bounds, Step 1 returns a bounded least-squares minimizer on `A`_k: its fitted vector is unique, but zhat itself is unique only if the free columns have full column rank.
  - The minimum-norm (bounded) least-squares solution is obtained only by Step 2 with α = 1 and `Z` = I (exact up to rounding if `status.polish` is `true` or the anchor is feasible, within the supported range of row scales, otherwise within the solver accuracy); other α select by the L1/L2 distance to the unbounded anchor zhat0, not by the norm of z.
  - For α = 0, the Lasso minimizer need not be unique, and the one returned depends on the solver (`linprog`, a vertex of the optimal set, by default in mclsp; CLARABEL in rclsp and pyclsp).
- **Units and `r` > 1.** Multiplying `C`, `S`, `M` and `b` by a common factor s leaves the estimate unchanged in the following cases, since the tolerances follow the scale of the problem:
  - for `r` = 1 without `scale`, and with `'scale', true` for α = 0 and α = 1 (tested for factors from 10⁻¹² to 10⁴, and without `scale` up to 10⁹; before the bound tolerance of Step 1 and the rows of Step 2 followed the scale of `A`, a factor of 10⁹ changed the Step 1 estimate and one of 10⁶ the Step 2 estimate);
  - not with `'scale', true` and 0 < α < 1, by the definition of the Elastic Net: the scaled displacement u − u_a changes with s, the L1 term by s and the squared L2 term by s², so that their relative weight depends on the units (with `C` = [[3, 2, 2, −2], [−3, 3, −3, 2]], `b` = (2, −1), 0 ≤ x ≤ 2 and α = 0.5, multiplying `C` and `b` by 0.01 moves x₁ from 0.3195 to 0.3956);
  - not for `r` > 1 and `'scale', false`: the refinement block `Q` = diag(−sign(e_M)) has entries ±1 in any units, so the minimum-norm trade-off between x and the `Q` slacks depends on the units of `M` and `b` (for `C`, `M` and `b` multiplied by 10⁻⁹, x can change by the order of x itself). With `'scale', true`, the columns of `Q` are equilibrated like the others, and the estimate does not depend on a common factor.
- **`r` > 1 and rounding.** The signs in `Q` depend on the residual of each model row. An exact zero can round to a value above `tolerance` times that row's own terms, especially when those terms are themselves near zero. A residual near the cutoff can also fall on either side. The resulting slack changes the next fit and can change x by the order of x itself. The rule is the same in mclsp, rclsp and pyclsp but rounding differs across BLAS and LAPACK builds. In the two sets q11r2 and q22r2, sign patterns differed on all 58 fits that failed the parity check, including one whose z agreed to rounding but whose rank differed ([Tests and Parity](#tests-and-parity)). Compare the model-row fit (`nrmse_partial`) and the constraint rows as well as x.
- **Solver paths with nearly dependent columns.** When the free columns of `A`_k are nearly dependent (e.g. two almost equal columns), a solver can return a point within its tolerance that meets every row only to its tolerance (e.g. 10⁻⁹ of its terms) and has a much lower objective than the exact minimizer of the Step 2 program, which must move far along the near-null direction to meet the rows to their rounding; the solver point is then kept with `status.polish` `false`. Which point is returned depends on the solver path: `quadprog`, OSQP and CLARABEL keep the solver point, whereas the dual Newton method (without the toolbox) returns the exact minimizer, so the result can differ between installations, MATLAB releases, platforms and implementations (rclsp itself returns either point depending on the order of the rows).
- **Units of x and 0 < α < 1.** Multiplying `b` and the finite bounds by a positive factor s multiplies the L1 distance by s and the squared L2 distance by s². For a fixed 0 < α < 1, large numerical values therefore favor Ridge and small values favor Lasso. The endpoint objectives keep their minimizers up to the change of units; the Lasso minimizer need not be unique.
  - With `C` = [[3, 2, 2, −2], [−3, 3, −3, 2]], `b` = (2, −1), 0 ≤ x ≤ 2 and α = 0.5, x₁ = 0.3956 equals the Lasso estimate, but with `b` and the bounds multiplied by 100 (x in a unit 100 times smaller), x₁/100 = 0.3502, close to the Ridge estimate 0.3492.
  - In [MATLAB Example 6](#6-choosing-α-by-cross-validation-clsp_cv_alpha), use the third bounded replication (`rng(7)` for the data including the initial unbounded draw; four folds with `'seed', 3`). On R2026b, fitting `s*b` with s = 0.001, 1 and 1000 gave mean fold RMSE divided by s of 0.4662, 0.4662 and 0.4697 respectively at α = 0.25. Ridge gave 0.4698 at all three scales. The [rclsp 3.0.1 README](https://github.com/econcz/rclsp/blob/cran-3.0.1/README.md#limitations) reports the previously quoted 0.7648, 0.7492 and 0.7491 without identifying the draw. Rerunning its 20 published Example 6 replications did not reproduce that triplet.
  - Fix the units of the data before choosing α, or use α = 0 or α = 1.
- **Scaling.** The tolerances are relative (to the terms of each row and of each gradient component (|`A`_k|ᵀ(|`A`_k|·|z| + |`b`|))_j, the size of each unknown, the scale s_u of the unknowns and σ_max), but by default the columns are not scaled, and columns of very different magnitude are hard for both steps: the bounded Step 1 may then fall back or not converge, and Step 2 may fall back to zhat.
  - With `'scale', true` (or with columns rescaled to unit norm before the fit), such failures are rare. The fallbacks keep a feasible Step 1 estimate and are reported (see [Warnings and Troubleshooting](#warnings-and-troubleshooting)).
  - If no singular values are discarded, scaling does not change the (bounded) least-squares fit, but it changes the minimum-norm selection of underdetermined problems, which is then made in the scaled variables (see `scale` in [`clsp`](#estimator-clsp-and-clsp_solve)).
- **Heuristic diagnostics.** The t-tests compare the observed NRMSE with the mean of a resampled or simulated null sample (for the bootstrap, close to the observed value by construction); the sensitivity bands are condition-weighted heuristics without statistical coverage; the RMSA and the correlogram describe the geometry of the constraint rows and the effect of deleting them, not statistical significance. The diagnostic refits that failed are counted but still included (see [Diagnostics](#diagnostics)).
- **Cross-validation assumptions.** `clsp_cv_alpha` holds out random model rows and never constraint rows: this assumes that random row splits suit the application (blocked or forward folds for time-dependent data are not provided), and constraint rows computed from the observed `b`_M leak the held-out outcomes. Small differences between the candidates need not translate into a better estimate (Example 6).
- **Dense linear algebra and problem size.** All matrices are dense MATLAB matrices (sparse inputs are converted), including the projector `Z` of size (n + s) × (n + s), which is stored also when it is the identity.
  - Every fit computes an SVD of `A`·`Z` (in every refinement iteration) and checks the idempotency of `Z` by the dense product `Z`·`Z`. The toolbox solvers also receive dense matrices, so time and memory grow quickly with the number of unknowns.
  - `clsp_corr` (k refits), `clsp_ttest(model, 'simulate', true)` (`sample_size` refits) and `clsp_cv_alpha` (`numel(alphas)`·`folds` refits) multiply the cost.

## MATLAB-Specific Differences

mclsp 1.1.4 follows rclsp 3.1.0 and pyclsp 5.1.0 in its algorithm, defaults, statuses, warnings and errors. The differences are:

- **Solvers.** `quadprog` replaces OSQP (α = 1) and CLARABEL (0 < α < 1). `linprog` replaces CLARABEL for the Lasso (α = 0) and HiGHS in the linear programs of the polishes. The bounded least-squares fallback of Step 1 uses `lsqlin` (CLARABEL in rclsp and scipy's BVLS in pyclsp). The dual Newton method of mclspl2 replaces the retry of OSQP with CLARABEL at α = 1.
  - The retries differ accordingly ([Solvers and Verification](#solvers-and-verification)): `linprog` is retried with `quadprog`, and `quadprog` at 0 < α < 1 with the tolerances 10⁻⁸ of CLARABEL instead of CLARABEL with `static_regularization_constant` = 10⁻¹². mclsp takes no solver options (the `...` of rclsp, the keyword arguments of pyclsp); `solver_args` holds only the solver (`struct('solver', 'QUADPROG')`, or `struct()` if none was given), and the refits reuse it at every α at which it applies (`'linprog'` only at α = 0, `'dual newton'` only at α = 1).
  - Two adaptations of the matrix passed to `quadprog` and `linprog` are specific to mclsp: the entries of a truncated `A`_k at its rounding noise are 0, and dependent rows are passed as an independent subset (see *Scaling of the program*). Without them, the exact simplex and interior-point methods of MATLAB cut the optimum off or declared a feasible program infeasible (a Lasso objective of 11.5 instead of 3 on a 4 × 2 table, reported as *'optimal'*).
  - The bounds of `quadprog` are rows of A·x ≤ b multiplied by s_d/v_j for every try (rclsp and pyclsp: not for OSQP, whose stopping criteria apply to the unscaled constraints), and `linprog` receives them as bounds.
  - The Ridge solutions agree with rclsp and pyclsp to rounding (the polishes are exact), and so do the Elastic Net solutions after the exact polish; the Lasso minimizer can be non-unique: `linprog` returns a vertex of the optimal set and CLARABEL an interior point, with the same objective and fit, and the exact polish keeps each in its place.
- **Without the Optimization Toolbox.** At α = 1 the default `quadprog` attempt records *'SolverError: quadprog (Optimization Toolbox) is not available'* in `status.retry` and the dual Newton method solves the program. The linear programs of the polishes use a dense bounded-variable two-phase simplex method. At α < 1 a fit that needs a solver falls back to zhat with a warning. Step 1 has no `lsqlin` fallback: if the active set does not converge, the last feasible estimate is kept with a warning and `status.step1` is *'not converged: \<reason\>'*. Nearly dependent columns can give different solver points ([Limitations](#limitations)). With badly scaled residual slacks the dual Newton point can fail verification, in which case the fit returns zhat with a warning.
- **Messages.** The messages are ASCII (MATLAB R2016b reads `.m` files in the encoding of the platform): ‖A_k⁺·(A_k·z - w*)‖₂ is written `||A_k^+*(A_k*z - w*)||_2`, A_k·z = w* as `A_k*z = w*`, ≥ as `>=`, α as alpha and "CVXR BVLS" as "lsqlin BVLS". The messages of the toolbox solvers are suppressed.
- **Value semantics.** MATLAB structs are values: `clsp_corr`, `clsp_ttest` and `clsp_cv_alpha` return the updated model as a second output, and a failed refit leaves the model passed in unchanged.
- **Random numbers.** `clsp_ttest` and `clsp_cv_alpha` seed the generator with `rng(seed)` (the stored seed 123456789 or the given one) and restore its state afterward, also after an error; the samples and folds differ from those of pyclsp and rclsp. `clsp_ttest` recomputes its sample on every call (pyclsp and rclsp cache it by settings): with the same seed, a repeated call gives the same sample, and `'reset'` is accepted for API parity only.
- **Cross-validation retries.** `clsp_cv_alpha` retries a failed fold fit once with the other solver at α = 1 (the dual Newton method) and α = 0 (`quadprog`); rclsp and pyclsp retry every α with CLARABEL, and mclsp has no second solver for 0 < α < 1 (such a fold makes its α invalid, with a warning; `quadprog` has already been retried within the fit).
- **Indexing and types.** Indices are 1-based (`C_idx`, `S_idx`, `constraint`, the folds); `[]` replaces *None* and `NULL`; `bounds` are a numeric `[lo hi]` pair or an n × 2 matrix with `-Inf`/`Inf` for an unbounded side (NaN is an error; rclsp also accepts `NA` and lists of pairs). Text and complex values in numeric inputs are errors (`mclsp:input`), also in refits and in the diagnostics; sparse matrices are used as dense ones. As in rclsp, a malformed solver option is an input error and an unknown name warns and returns zhat if Step 2 needs that solver. `iteration_limit` and `r` above 2^31 − 1 are stored as 2^31 − 1.
- **Rounding.** MATLAB's LAPACK and BLAS round differently from the reference LAPACK and OpenBLAS of rclsp and pyclsp, so that results at the level of rounding differ (see [Tests and Parity](#tests-and-parity)): in tables with totals of about 10¹⁰, cells can differ by a few times eps·max|`b`| (about 10⁻⁶), and the residual signs of `r` > 1 can differ where a residual is rounding noise in one implementation and exactly 0 in the other ([Limitations](#limitations)).
- **GNU Octave.** Without the toolbox, α = 1 runs in GNU Octave 11.3 (Step 2 by the dual Newton method), and α < 1 returns zhat with a warning where a solver is needed. All 103 checks of `tests/test_mclsp.m` that do not need the toolbox pass. On the 2694 parity problems at α = 1, Octave agreed with rclsp in 2591 fits, with no errors; its differences are of the classes in the table below plus `own/general0`, where Step 2 is skipped and zhat takes the other of two equal columns, as in mclspl2. The optim package was not tested. GNU Octave 7.3 is not supported.
- **Toolbox detection.** The toolbox solvers are used only when `quadprog`/`linprog`/`lsqlin` and `optimoptions` exist; GNU Octave's optim package (other signatures, no `optimoptions`) counts as no toolbox.

## Tests and Parity

`tests/test_mclsp.m` checks the estimator against reference fits and a correlogram of pyclsp 5.0.0 (which mclsp still reproduces), the regressions of the release checks and the cases of rclsp 3.1.0 and pyclsp 5.1.0 (componentwise tolerances of Step 1, the polishes, every row of Step 2, held variables, connected blocks, exact zero rows, the range warning, complex and infinite bounds, range-safe norms, `solver_args` and the reuse of `cond_tolerance` and the solver by the refits, the tails of `clsp_ttest`). It runs as a script or with `runtests` (one test case):

```matlab
addpath('path/to/mclsp/tests'); test_mclsp
runtests('path/to/mclsp/tests/test_mclsp.m')
```

On macOS arm64, both `test_mclsp` and `runtests` passed: 123 checks on R2026b Update 1 with the Optimization Toolbox and 104 on R2025b Update 7 without it; GNU Octave 11.3 passed 103. All 12 numbered README examples and the `Examples` sections of all six public functions ran on both releases. R2026b reproduced the displayed README outputs. In Example 4, R2025b returned zhat with a warning at α = 0 and 0.5 and reported *'optimal'* with *'DUAL NEWTON'* at α = 1. In Example 6, all 20 R2026b replications were informative; none were informative on the toolbox-free installation.

**Parity with rclsp 3.1.0 at α = 1.** Nine problem sets of the release check (2694 general, AP and CMLS problems with bounds, signed slacks, scaling, `r` = 2, grouped totals, zero diagonals, Z masks, rows of very different scales and nearly dependent columns) were run at α = 1. A fit agrees if z agrees within 10⁻⁶ relative to max(1, |z_j|) and `step1`, `final` (up to its reason), `polish` and `rank` agree.

| Set | Problems | R2026b vs rclsp | R2026b vs pyclsp | R2025b vs rclsp | R2025b vs pyclsp | pyclsp vs rclsp |
|---|---:|---:|---:|---:|---:|---:|
| cases | 84 | 79 | 79 | 81 | 81 | 83 |
| bat0 | 350 | 329 | 331 | 329 | 331 | 347 |
| bat1 | 350 | 332 | 329 | 331 | 328 | 343 |
| bat2 | 350 | 340 | 339 | 339 | 338 | 347 |
| own | 360 | 341 | 341 | 338 | 338 | 354 |
| q11r1 | 300 | 299 | 299 | 299 | 299 | 300 |
| q11r2 | 300 | 270 | 271 | 270 | 271 | 299 |
| q22r1 | 300 | 300 | 300 | 300 | 300 | 300 |
| q22r2 | 300 | 272 | 271 | 272 | 271 | 299 |
| **All** | **2694** | **2562** | **2560** | **2559** | **2557** | **2672** |

Each differing `(set, case)` is counted once. A change of residual sign is counted separately only when the change in z exceeds rounding at the scale of `b`.

| Difference from rclsp at α = 1 | R2026b | R2025b | Evidence from the per-case fits |
|---|---:|---:|---|
| Rounding | 43 | 43 | Maximum absolute differences of 0.84 to 47 times `eps*max(abs(b))`; maximum componentwise relative difference 1.62·10⁻⁴ (`bat1/ap24`). Rank also differs on `q22r2/q151` and `bat1/ap89`; polish differs on the latter. |
| Rounding beyond the supported row-scale range | 1 | 1 | `cases/tot_5e+13`: a factor of 5·10¹³ between row scales triggers the warning. The maximum absolute difference is 4.93 times `eps*max(abs(b))`; a cell of order 1 differs by about 2.4 % despite both fits reporting *'optimal'*. This case is additional to the 43 above. |
| Residual-sign refinement (`r` > 1) | 79 | 79 | The first-fit sign patterns differ. Of these 79, 30 are in q11r2, 27 in q22r2 and 22 in the other sets. `q22r2/q151` also changes signs but z agrees to rounding; it is counted in the first row. |
| Status only | 7 | 6 | z agrees within tolerance. On R2026b there are three rclsp fallbacks, two *'optimal_inaccurate'* results in rclsp and two polish-only differences. R2025b agrees with the fallbacks on `cases/short_1e-12` and `cases/three_blocks` but adds a fallback on `bat1/ap54`. |
| Solver path with equal or nearly dependent columns | 1 | 4 | On `bat0/g18` both fits meet the rows but allocate values differently between two equal columns. R2025b also differs on `own/general20`, `own/cmls36` and `own/cmls92`: the dual Newton point fits the rows more closely while rclsp accepts a lower objective at its feasibility tolerance. |
| Ill-conditioned fit with a different Step 1 estimate | 1 | 1 | `own/cmls52`: values reach 1.8·10¹¹ and σ_min/σ_max ≈ 3·10⁻¹²; rclsp, pyclsp and CLSPModels.jl disagree with one another as well. Both releases return an *'optimal'* Step 2 point (R2025b by the dual Newton retry; before the line-search fix it fell back to zhat). *'optimal'* means that the point passed mclsp's numerical verification at its tolerances: every bound is met, the retained rows within their scaled tolerance and the Ridge objective within the allowance of the comparison with zhat (R2025b: 6.1·10⁻⁵ relative above its own feasible Step 1 point, allowance about 1.2·10⁻⁴); it does not establish a global or unique optimum. ρ, the residual of the retained rank-3 system, is 0.097381 on both releases against 0.097358 for rclsp, equal within the cancellation of values of order 10¹¹. The raw residual ‖`b` − `A`z‖₂ of the seven original rows is 3.07 (R2026b) and 3.39 (R2025b; 3.392339 for its former fallback) against 4.32 for rclsp; it is not the objective of either step. |
| Dual Newton point rejected by the objective check | 0 | 1 | `bat2/g92`: with residual slacks of order 10⁵, the objective exceeds that of zhat (5.28·10¹¹ vs 3.06·10¹¹). R2025b falls back; R2026b agrees with rclsp. |
| **Differences** | **132** | **135** | **2694 − 2562** and **2694 − 2559** |

**α < 1.** On *cases*, *q11r1* and *bat2* (734 problems at each α), the counts distinguish agreement of z alone from agreement of z and status. The tolerance for z is the same as above.

| Release vs rclsp | α | z alone | z and `final` kind | z and all four parity fields |
|---|---:|---:|---:|---:|
| R2026b | 0 | 606 | 603 | 599 |
| R2026b | 0.5 | 721 | 718 | 715 |
| R2025b | 0 | 567 | 268 | 268 |
| R2025b | 0.5 | 607 | 271 | 271 |

At α = 0 different points can attain the same minimum L1 distance: `linprog` can return a vertex where CLARABEL returns another point. Of the 131 R2026b fits that differ in z or `final`, 126 have a non-unique minimizer or rounding at large totals, three have an *'optimal_inaccurate'* status in rclsp and two (`cases/seven_8e15` and `cases/seven_zero`) have a lower MATLAB objective (8.7 vs 9.325, confirmed by an independent `linprog` solve). At α = 0.5 the 16 differences in z or `final` consist of 12 rounding-scale differences and four status changes. These include two `quadprog` fallbacks where CLARABEL succeeds. On R2025b at each α, 268 fits finished *'optimal'* without a solver, one skipped Step 2 and the 465 that needed a solver fell back to zhat.

## What's New in 1.1.4

Version 1.1.4 has a new cover image, which is now stored in the repository (`resources/mclsp.png`, with a small copy for GNU Octave in `doc/mclsp.png`); the code and the results are unchanged. The notes of versions 1.1.2, 1.1.1, 1.1.0 and 1.0.0 follow.

Version 1.1.2 republishes version 1.1.1 with the File Exchange metadata in the `.mltbx`: tags, a cover image and the Optimization Toolbox as a required product, which is needed only for a fit at α < 1; the code and the results are unchanged. The notes of versions 1.1.1, 1.1.0 and 1.0.0 follow.

Version 1.1.1 adds the MATLAB package definition `resources/mpackage.json` (version, identifier, release compatibility) for MATLAB Central File Exchange and the MATLAB Package Manager (`mpminstall`), a File Exchange badge and the installation from File Exchange, the GitHub release and conda; the code and the results are unchanged. The notes of versions 1.1.0 and 1.0.0 follow.

Version 1.1.0 republishes version 1.0.0 (2026-12-06) under a new number for MATLAB Central File Exchange, which does not accept a version twice; the code and the results are unchanged, and the version references in the documentation are updated. The notes of version 1.0.0 follow.

Version 1.0.0 is the first release: the MATLAB implementation of the methodology of pyclsp 5.1.0 and rclsp 3.1.0 for every α, with the Optimization Toolbox, after Stata's clsp; the toolbox-free version at α = 1 is mclspl2 (Stata's clspl2). The full list is in [CHANGELOG.md](CHANGELOG.md).

- `clsp` and `clsp_solve`: the two-step CLSP estimator with the canonical form `A` = [`C` | `S`; `M` | `Q`] (AP (TM), CMLS (RP) and general problems), the iterated (`'r'` > 1), bounded (`'bounds'`, `'slack_sign'`) and scaled (`'scale'`) first step on `A`_k and the verified second step (Lasso by `linprog`, Ridge and Elastic Net by `quadprog`), with the retries, the polishes and the fallback to zhat.
- Componentwise tolerances: the bounded first step judges every variable against the magnitude of its own terms (release threshold, KKT and bound tolerances), fixes a clipped variable that changes a row and solves again, and its least-squares solves (and zhat0) are refined once in the rows; Step 2 checks every row of its result in its own terms, with a floor equal to the rounding of its unknowns, instead of ‖`A`_k z − w*‖₂ in the scale of the largest rows.
- Step 2 is solved in the correction from the bounded first-step fit, with every row scaled to its own terms and every bound to the size of its variable; the variables that a row holds at a bound are set to it; the α = 1 polish checks every row and releases the variables that an unmet row needs; with a diagonal `Z`, the solution is polished to the exact minimizer for every α.
- Connected blocks of `A` with no unknown in common are solved apart when their scales differ by more than 10⁶, a warning reports a connected block whose rows differ in scale by more than 10¹² (the supported range), and exact zero rows are left out of `A`_k.
- The norms (ρ, `residual`, `eq_error`, the NRMSE, R², the bands and the norms of the diagnostics) and the column lengths of `'scale'` are computed without overflow or underflow.
- `clsp_corr`, `clsp_ttest`, `clsp_cv_alpha` and `clsp_summary`; the refits reuse `cond_tolerance` and the solver of the fit (`solver_args`), `p_one_right` is computed from the upper tail.
- The exact dual semismooth Newton method of mclspl2 (the retry after `quadprog` at α = 1, and the second step without the Optimization Toolbox) and a dense simplex method for the linear programs of the polishes without the toolbox.
- Input validation with `mclsp:input` (complex and infinite `bounds` included).
- Test suite `tests/test_mclsp.m` (123 checks on R2026b with the toolbox, 104 on R2025b without it and 103 in GNU Octave 11.3) and the parity checks with rclsp 3.1.0 and pyclsp 5.1.0 described in [Tests and Parity](#tests-and-parity).

## Citing

If you use CLSP in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used:

mclsp, version 1.1.4: A Modular Two-Step Convex Optimization Estimator for Ill-Posed Problems [MATLAB package]. [https://github.com/econcz/mclsp](https://github.com/econcz/mclsp)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{mclsp,
  title   = {mclsp: A Modular Two-Step Convex Optimization Estimator for
             Ill-Posed Problems},
  note    = {MATLAB package version 1.1.4},
  url     = {https://github.com/econcz/mclsp}
}
```

## Acknowledgments

The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
