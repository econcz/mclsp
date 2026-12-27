# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [1.1.4] – 2026-12-28

The code and the results are unchanged.

### Changed

- A new cover image with a symbol and the name of the package: `resources/mclsp.png` for the README, the `.mltbx` and File Exchange and `doc/mclsp.png` (small) for GNU Octave. It is now stored in the repository, and `resources/extensions.json` names it for the Add-On Manager of MATLAB.
- The version references in the help text and README name 1.1.4.


## [1.1.2] – 2026-12-07

The code and the results are unchanged.

### Changed

- The `.mltbx` of the GitHub release carries the File Exchange metadata: tags, a cover image and the Optimization Toolbox as a required product, which is needed only for a fit at α < 1.
- The version references in the help text and README name 1.1.2.


## [1.1.1] – 2026-12-07

The code and the results are unchanged.

### Added

- The MATLAB package definition `resources/mpackage.json`: name, version, identifier (that of the `.mltbx`), release compatibility (R2016b or later), for MATLAB Central File Exchange and the MATLAB Package Manager (`mpminstall`).
- A File Exchange badge and the installation from File Exchange, the `.mltbx` of the GitHub release and conda in the README.

### Changed

- The version references in the help text and README name 1.1.1.


## [1.1.0] – 2026-12-07

Version 1.0.0 republished under a new number for MATLAB Central File Exchange, which does not accept a version twice. The code and the results are unchanged.

### Changed

- The version references in the help text, README and test headers name 1.1.0.


## [1.0.0] – 2026-12-06

The first release: the MATLAB implementation of the CLSP methodology of pyclsp 5.1.0 and rclsp 3.1.0 for every α, with the Optimization Toolbox, after Stata's clsp; the toolbox-free version at α = 1 is mclspl2 (Stata's clspl2). This amended release replaces the earlier tags 1.0.0 (2026-11-29) and 1.0.1 (2026-12-02), which implemented pyclsp 5.0.0/5.0.1 and rclsp 3.0.0/3.0.1; their changes are included. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `clsp` and `clsp_solve`: the two-step CLSP estimator with the canonical form A = [C | S; M | Q] (AP (TM), CMLS (RP) and general problems), the iterated (`r` > 1), bounded (`bounds`, `slack_sign`) and scaled (`scale`) Step 1 on A_k and the verified Step 2 (Lasso by `linprog`, Ridge and Elastic Net by `quadprog`), with the retries, the polishes and the fallback to zhat.
- Step 1 with componentwise tolerances (rclsp 3.1.0): a fixed variable is released when its KKT violation exceeds the rounding level of its gradient, made up of the rounding levels of its own rows, and a solution is accepted when every violation is within `tolerance` times the terms of its own gradient (one normwise tolerance hid the violation of a small variable next to large ones: `C` = I₂, `b` = (10⁸, 1) with bounds (0, 2·10⁸) gave zhat = (10⁸, 0)); the bound tolerance is `tolerance` times the size of each variable in its smallest row, at least the rounding level of its rows, with no floor of 1; a free variable whose clipping changes a row by more than its rounding level is fixed at the bound and the free problem is solved again; a cycle whose point passes the verification ends with *'converged'*; the `lsqlin` fallback snaps a component to a bound within `tolerance` times its own size.
- zhat0 and the least-squares solves of Step 1 are refined once in the rows of A_k, so that small rows next to large ones are met with any BLAS; exact zero rows of A·Z are left out of A_k (an inconsistent one adds b_i² to ρ² and `residual`²; they do not count in the default cutoff), and `sv_discarded` holds min(m, n) − `rank` values.
- The residual-sign refinement (`r` > 1) counts an entry of e_M as 0 within `tolerance` times the terms of its own row.
- Step 2 checks every row of its result in its own terms, with a floor equal to the rounding of its unknowns (and of a truncated A_k), on every path (anchor, solver, polish), instead of ‖A_k z − w*‖₂ in the scale of the largest rows; it is solved in the correction from the bounded Step 1 fit, with every row scaled to its own terms and every bound of `quadprog` to the size of its variable; the variables that a row holds at a bound are set to it; the α = 1 polish checks every row and releases the variables that an unmet row needs; with a diagonal Z, a verified solution is polished to the exact minimizer for every α (a primal active-set method). `status.retry` lists the reasons of all retries, separated by "; ", and `status.polish` is reported for every α.
- Solver mapping: `linprog` for α = 0 (retried with `quadprog`), `quadprog` for α > 0 (retried with the exact dual semismooth Newton method of mclspl2 at α = 1 and with the tolerances 10⁻⁸ for 0 < α < 1); the linear programs of the polishes are solved by `linprog` or, without the Optimization Toolbox, by a dense bounded-variable simplex method (the one of Stata's clspl2). The entries of a truncated A_k at its rounding noise are passed to the solvers as 0, and dependent rows as an independent subset, without which MATLAB's simplex and interior-point methods cut the optimum off or declared a feasible program infeasible.
- Connected blocks of A·Z with no unknown in common are solved apart (Step 1 and Step 2 each at its own scales, with the singular-value cutoff of the whole model) when their scales differ by more than 10⁶, and a warning reports a connected block whose rows differ in scale by more than 10¹² (the supported range).
- Field `solver_args` records the solver requested for the fit (`struct()` if none). Diagnostic refits reuse it with `cond_tolerance` at every α at which the solver applies. If Step 2 needs an unknown solver, `mclsp:warn` reports the fallback to zhat, `status.solver` records the attempted name and `status.final` gives the reason. A malformed solver option still raises `mclsp:input`.
- `clsp_corr`, `clsp_ttest`, `clsp_cv_alpha` and `clsp_summary`, the diagnostics of pyclsp; `p_one_right` of `clsp_ttest` is computed from the upper tail (1 − `p_one_left` was 0 for a large t).
- ρ, `residual`, `eq_error`, the NRMSE, R², the sensitivity bands, the norms of the diagnostics and the column lengths of `scale` are computed without overflow or underflow.
- Input validation with `mclsp:input`: real numeric `C`, `S`, `M`, `b` and `Z` (also in refits; sparse ones as dense), real scalar options and flags, `bounds` (a complex endpoint: "bounds must be real, not complex."; lo = `Inf` or hi = `-Inf` rejected), seeds in [0, 2^32 − 1], `sample_size` and `folds` up to 2^31 − 1 (as pyclsp), a `b` with more entries than the rows of C and M with `zero_diagonal`, a `Z` of the wrong shape or not symmetric and idempotent (an absolute check within `tolerance`) and a fitted model for the diagnostics; the toolbox solvers are used only with `optimoptions` (GNU Octave's optim package counts as no toolbox).
- Help texts in the detail of rclsp's manual pages (description, syntax, arguments, details, returns, warnings and troubleshooting, limitations, references, see also, examples) for `clsp`, `clsp_solve`, `clsp_corr`, `clsp_ttest`, `clsp_cv_alpha` and `clsp_summary`.
- Verified `tests/test_mclsp.m` (directly and with `runtests`), all 12 README examples and all six public help example sections on R2026b Update 1 (123 checks with the Optimization Toolbox) and R2025b Update 7 (104 checks without it), and the suite in GNU Octave 11.3 (103 checks). At α = 1 the per-case comparisons with rclsp 3.1.0 gave 132 differences in 2694 problems on R2026b and 135 on R2025b. [Tests and Parity](README.md#tests-and-parity) accounts for each difference and reports the comparisons at α = 0 and 0.5 on 734 problems each.

### Fixed (found in the independent release review)

- GNU Octave: the bounded Step 1 keyed its visited active sets with MATLAB's `%bx` format, which Octave rejects ("sprintf: invalid format specified"); every bounded fit failed, e.g. `clsp('C', eye(2), 'b', [1 1], 'bounds', [0 2])`. The key is now written with `%.17g`, which identifies every double exactly; MATLAB results are unchanged.
- The line search of the dual Newton method ignores breakpoints from components of Bᵀd within the rounding of the product (|(Bᵀd)ᵢ| ≤ 8·eps·‖Bᵀd‖). With GNU Octave's LAPACK, two equal columns of B rounded 3·10⁻¹⁶ apart produced a breakpoint near t = 10¹⁵ on a feasible set of one point, and Step 2 fell back to zhat (`lppinv` with its rows scaled by 10¹²). The filter also drops a genuine breakpoint of such a small component, so that the search is exact only on the pieces between the breakpoints it keeps; if it then finds no maximizer, the trial step is t = 1. A trial step is halved until it passes the Armijo test or a rounding guard (a smaller ‖F‖ with the dual lower by no more than its rounding), at most down to 10⁻¹⁰ of the first trial and only while λ still changes; if the Newton direction gives no accepted step, the gradient direction is tried, and if neither does, the iterations stop and the face solve and the verification decide. On the 2694 parity problems, R2026b is unchanged; on R2025b only `own/cmls52` changes: it now returns an *'optimal'* Step 2 point instead of zhat (see the parity table in the README for what this status establishes).
- GNU Octave: the dense simplex of the polishes no longer prints Octave's singular-matrix warning (a singular basis already returns NaN).
- `tests/test_mclsp.m`: the check of a missing string as `solver` runs only where `missing` exists (R2017a), so that the suite does not require R2017a.
