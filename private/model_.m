function model = model_()
% MODEL_ An empty (unfitted) CLSP model with the default settings.
model = struct( ...
    'A',               [], ...          % design, [C|S;M|Q]
    'A_base',          [], ...          % design without Q
    'spec',            [], ...          % fit specification
    'C_idx',           [], ...          % size of the C block
    'S_idx',           [], ...          % columns of the S block
    'b',               [], ...          % right-hand side
    'Z',               [], ...          % B-D subspace matrix
    'rcond',           false, ...       % cutoff of A_k
    'tolerance',       sqrt(eps), ...   % tolerance
    'cond_tolerance',  [], ...          % cutoff of kappa ([]: 1e-14)
    'solver_args',     struct(), ...    % solver of the fit
    'iteration_limit', 50, ...          % limit of iterations, passes
    'x_lb',            [], ...          % lower bounds on x
    'x_ub',            [], ...          % upper bounds on x
    'bounds',          [], ...          % bounds on x (as given)
    'slack_sign',      false, ...       % S slacks >= 0
    'scale',           false, ...       % column scaling
    'r',               0, ...           % number of iterations
    'r_max',           1, ...           % requested iterations
    'zhat',            [], ...          % first-step estimate
    'zhat0',           [], ...          % unbounded estimate
    'rank',            [], ...          % effective rank of A*Z
    'sv_discarded',    [], ...          % discarded singular values
    'fixed',           [], ...          % final working set
    'fixed_at',        [], ...          % pass of fixing
    'final',           true, ...        % inclusion of Step 2
    'alpha',           1, ...           % weight of Step 2 (Ridge)
    'z',               [], ...          % final solution
    'rho',             NaN, ...         % residual norm of A_k
    'residual',        NaN, ...         % residual norm of z
    'status',          [], ...          % solver statuses
    'x',               [], ...          % variable part of z
    'y',               [], ...          % slack part of z
    'kappaC',          NaN, ...         % spectral kappa(C)
    'kappaB',          NaN, ...         % spectral kappa(B^(r))
    'kappaA',          NaN, ...         % spectral kappa(A^(r))
    'rmsa',            [], ...          % total RMSA
    'rmsa_i',          [], ...          % list of row RMSA
    'rmsa_dkappaC',    [], ...          % list of d kappa(C)
    'rmsa_dkappaB',    [], ...          % list of d kappa(B)
    'rmsa_dkappaA',    [], ...          % list of d kappa(A)
    'rmsa_dnrmse',     [], ...          % list of d NRMSE
    'rmsa_dzhat',      [], ...          % list of d ||zhat||_2
    'rmsa_dz',         [], ...          % list of d ||z||_2
    'rmsa_dx',         [], ...          % list of d ||x||_F
    'rmsa_failures',   0, ...           % failed refits
    'r2_partial',      NaN, ...         % R^2 for the M block
    'nrmse',           NaN, ...         % NRMSE for A
    'nrmse_partial',   NaN, ...         % NRMSE for the M block
    'nrmse_ttest',     [], ...          % NRMSE sample of ttest
    'nrmse_ttest_failures', 0, ...      % failed refits
    'cv_alpha_result', [], ...          % result of clsp_cv_alpha
    'z_lower',         [], ...          % lower band
    'z_upper',         [], ...          % upper band
    'x_lower',         [], ...          % lower band
    'x_upper',         [], ...          % upper band
    'y_lower',         [], ...          % lower band
    'y_upper',         [], ...          % upper band
    'seed',            123456789);      % seed of the diagnostics
end
