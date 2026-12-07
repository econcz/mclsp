function [u, st, msg] = step2_solve_(A_y, d_0, u_hat, s_d, lb, ub, i_lb, ...
                                     i_ub, v, alpha, solver, retry, V_k, ...
                                     u0, s_u)
% STEP2_SOLVE_ min f(u - u0) subject to A_k*u = w*, lb <= u <= ub with
% `solver` ('QUADPROG', 'LINPROG' or 'DUAL NEWTON').
%   quadprog and linprog solve the program in the correction
%   y = (u - u_hat) / s_d (u = u_hat + s_d*y): A_y is A_k with each row
%   divided by its terms (A_k*y = 0), d_0 = (u_hat - u0) / s_d, the bounds
%   lb(i_lb), ub(i_ub) (those that a minimizer can reach, in units of u) are
%   multiplied by s_d / v_j and passed to quadprog as rows of A*x <= b (to
%   linprog as bounds, which the dual simplex method meets exactly), and
%   for 0 < alpha < 1 the objective is divided by the sum of its weights,
%   1 - alpha + alpha*s_d. The L1 norm is linearized as |d| <= t. quadprog
%   (interior-point-convex) runs with OptimalityTolerance =
%   ConstraintTolerance = 1e-10 and MaxIterations = 1000, or, if `retry`,
%   with 1e-8 (the default of CLARABEL), at which its interior point
%   converges also on badly scaled bound rows.
%   'DUAL NEWTON' (alpha = 1) solves min ||u - u0||_2^2 subject to
%   V_k'*u = V_k'*u_hat and all bounds exactly (dual_newton_), without a
%   toolbox. Returns u (in units of u), the status (the exit flags mapped
%   to 'optimal' (1), 'optimal_inaccurate' (2), 'user_limit' (0),
%   'infeasible' (-2), 'unbounded' (-3), else 'solver_error (exit flag
%   ...)') and an error message ('' if none).
u = []; st = ''; msg = '';
if strcmp(solver, 'DUAL NEWTON')                       % exact (alpha = 1)
    [uu, ok, r] = dual_newton_(V_k.', V_k.' * u_hat, u0, lb, ub, s_u, u_hat);
    if ok, u = uu; st = 'optimal'; else, msg = r; end
    return;
end
if ~any(strcmp(solver, {'QUADPROG', 'LINPROG'}))
    msg = sprintf('SolverError: unknown Step 2 solver ''%s''', solver);
    return;
end
if ~helpers_('toolbox', lower(solver))
    msg = sprintf(['SolverError: %s (Optimization Toolbox) is not ' ...
                   'available'], lower(solver));
    return;
end
n  = size(A_y, 2);
mr = size(A_y, 1);
d_0 = d_0(:);
i_lb = i_lb(:); i_ub = i_ub(:);
y_lb = (lb(i_lb) - u_hat(i_lb)) / s_d;                 % bounds on y
y_ub = (ub(i_ub) - u_hat(i_ub)) / s_d;
ws = warning('off', 'all');                            % (the messages of the
c_w = onCleanup(@() warning(ws));                      % solvers, e.g. a zero
try                                                    % H, are not passed on)
    if strcmp(solver, 'LINPROG')                       % Lasso: sum(t)
        lbv = -Inf(2 * n, 1); ubv = Inf(2 * n, 1);
        lbv(i_lb) = y_lb; ubv(i_ub) = y_ub;
        I = eye(n);
        opts = lp_opts_();
        [x, ~, flag] = linprog([zeros(n, 1); ones(n, 1)], ...
                               [I, -I; -I, -I], [-d_0; d_0], ...
                               [A_y, zeros(mr, n)], zeros(mr, 1), ...
                               lbv, ubv, opts);
    else
        % the bounds as rows of A*x <= b, each multiplied by s_d / v_j
        k_l = numel(i_lb); k_u = numel(i_ub);
        R_b = zeros(k_l + k_u, n);
        R_b(sub2ind(size(R_b), (1:k_l).', i_lb)) = -s_d ./ v(i_lb);
        R_b(sub2ind(size(R_b), k_l + (1:k_u).', i_ub)) = s_d ./ v(i_ub);
        r_b = [-(lb(i_lb) - u_hat(i_lb)) ./ v(i_lb); ...
               (ub(i_ub) - u_hat(i_ub)) ./ v(i_ub)];
        if retry
            opts = optimoptions('quadprog', 'Display', 'off', 'Algorithm', ...
                'interior-point-convex', 'OptimalityTolerance', 1e-8, ...
                'ConstraintTolerance', 1e-8, 'MaxIterations', 1000);
        else
            opts = optimoptions('quadprog', 'Display', 'off', 'Algorithm', ...
                'interior-point-convex', 'OptimalityTolerance', 1e-10, ...
                'ConstraintTolerance', 1e-10, 'MaxIterations', 1000);
        end
        if alpha == 1                                  % Ridge: ||y + d_0||^2
            [x, ~, flag] = quadprog(2 * eye(n), 2 * d_0, R_b, r_b, A_y, ...
                                    zeros(mr, 1), [], [], [], opts);
        else                                           % [y; t], t >= |y + d_0|
            I = eye(n);
            if alpha == 0                              % Lasso
                H  = zeros(2 * n);
                fv = [zeros(n, 1); ones(n, 1)];
            else                                       % Elastic Net
                c_s = 1 - alpha + alpha * s_d;
                H  = blkdiag(2 * alpha * s_d * I, zeros(n)) / c_s;
                fv = [2 * alpha * s_d * d_0; (1 - alpha) * ones(n, 1)] / c_s;
            end
            [x, ~, flag] = quadprog(H, fv, ...
                [I, -I; -I, -I; R_b, zeros(k_l + k_u, n)], ...
                [-d_0; d_0; r_b], [A_y, zeros(mr, n)], zeros(mr, 1), ...
                [], [], [], opts);
        end
    end
catch err
    msg = ['SolverError: ' regexprep(err.message, '\s+', ' ')];
    return;
end
switch flag
    case 1,  st = 'optimal';
    case 2,  st = 'optimal_inaccurate';
    case 0,  st = 'user_limit';
    case -2, st = 'infeasible';
    case -3, st = 'unbounded';
    otherwise, st = sprintf('solver_error (exit flag %d)', flag);
end
if ~isempty(x), u = u_hat + s_d * x(1:n); end
end
% an extra line to even the total number
