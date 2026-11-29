# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] – 2026-11-29

The first release: the MATLAB implementation of the CLSP 5.0 methodology of pyclsp 5.0.0 and rclsp 3.0.0 for every α, with the Optimization Toolbox, after Stata's clsp 2.0.0; the toolbox-free version at α = 1 is mclspl2 1.0.0 (Stata's clspl2). The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `clsp` and `clsp_solve`: the two-step CLSP estimator with the canonical form A = [C | S; M | Q] (AP (TM), CMLS (RP) and general problems), the iterated (`r` > 1), bounded (`bounds`, `slack_sign`) and scaled (`scale`) Step 1 on A_k (bounded-variable least squares verified by the KKT conditions, with an `lsqlin` fallback) and the verified Step 2 (Lasso by `linprog`, Ridge and Elastic Net by `quadprog`), with the dual Newton retry and the active-set polish at α = 1 and the fallback to zhat. The exact dual semismooth Newton method (the retry after `quadprog`, and the Step 2 without the Optimization Toolbox) is that of mclspl2: a regularized Newton direction, the exact maximizer of the dual along it, and a solve on the identified face if the multipliers stall in floating point, so that it converges also when the solution lies on the bounds.
- `clsp_corr`, `clsp_ttest`, `clsp_cv_alpha` and `clsp_summary`.
- Input validation with `mclsp:input`: real numeric `C`, `S`, `M`, `b` and `Z` (also in refits; sparse ones as dense), real scalar options and flags, seeds in [0, 2^32 − 1], `sample_size` and `folds` up to 2^31 − 1 (as pyclsp), and a fitted model for the diagnostics; the toolbox solvers are used only with `optimoptions` (GNU Octave's optim package counts as no toolbox).
- Test suite `tests/test_mclsp.m` (66 tests, 61 without the toolbox; reference fits and a correlogram of pyclsp 5.0.0, and the regressions of the release check).
