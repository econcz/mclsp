function [u, ok, reason] = dual_newton_(B, c, u0, lb, ub, s_u, u_r)
% DUAL_NEWTON_ The exact dual semismooth Newton method of mclspl2 (the
% Step 2 retry at alpha = 1 and its solver without the Optimization Toolbox):
% min ||u - u0||^2 s.t. B*u = c, lb <= u <= ub (B with orthonormal rows; u_r,
% here u_hat, a feasible point with B*u_r = c),
% solved by a semismooth Newton method on the dual: u(lambda) =
% clip(u0 - B'*lambda), the gradient F(lambda) = B*u(lambda) - c. The
% direction is the regularized Newton step (B_F*B_F' + mu*I) \ F on the free
% set, mu = min(1, ||F||/s_0) with s_0 = max(s_u, ||u0||_inf) (a singular
% B_F*B_F', e.g. a solution on the bounds, still gives a direction; near the
% solution, mu -> 0 and it is the Newton step), and the first trial step
% is the maximizer along the direction found by exact_step_ (the dual is
% piecewise quadratic: a flat segment is crossed to its breakpoint; exact
% on the pieces between the breakpoints it keeps, t = 1 if it finds none),
% halved until it passes an Armijo test or a rounding guard, at most to
% 1e-10 of the first trial and while lambda still changes; the gradient
% direction is the fallback, and without an accepted step the iterations
% stop. If lambda stalls (when |u|, |u0| >> its own accuracy, rounding
% can lose the digits of u), the program is solved in the primal on the face
% of lambda, anchored at u_r: u_F = u_r,F + B_F^+ r + N*N'*(u0_F - u_r,F),
% r = c - B*[u_A; u_r,F], N a basis of null(B_F), kept if ||F|| shrinks.
% Converged at ||F|| <= 1e-12*s_u; an exit at ||F|| <= 1e-6*s_u is left to
% the verification of the caller. (If |u0| exceeds |u| by ~1/eps, binary64
% cannot separate the feasible points by ||u - u0||^2 nor sign their KKT
% multipliers: the face solve is then optimal on its face only.)
ok = true; reason = '';
if ~all(isfinite([u0(:); c(:); u_r(:); B(:)])) || any(isnan([lb(:); ub(:)]))
    u = u_r; ok = false;
    reason = 'non-finite input (u0, c, u_r or B)';
    return;
end
lam = zeros(size(B, 1), 1);
tolF = 1e-12 * s_u;
s_0 = max([s_u; abs(u0)]);
if size(B, 1) == 0                                     % A_k = 0: clip(u0)
    u = min(max(u0, lb), ub);
    return;
end
for it = 1:1000
    v = u0 - B.' * lam;
    u = min(max(v, lb), ub);
    F = B * u - c;
    nF = norm(F);
    if nF <= tolF, return; end
    g0 = 0.5 * (u - u0).' * (u - u0) + lam.' * F;
    iF = find((v > lb) & (v < ub));                    % free coordinates
    acc = false;
    for newton = [1, 0]
        if newton
            mu = min(1, nF / s_0);                     % regularization
            if isempty(iF)
                d = F;
            else
                BF = B(:, iF);
                Hm = BF * BF.';
                Hm = (Hm + Hm.') / 2;
                [X, L] = eig(Hm);
                L = max(diag(L), 0);
                d = (X ./ (L + mu).') * (X.' * F);
            end
        else
            d = F;                                     % gradient ascent
        end
        slope = F.' * d;
        t = exact_step_(v, B.' * d, lb, ub, slope);    % else a unit step
        if ~(t > 0 && isfinite(t)), t = 1; end
        t_min = 1e-10 * min(1, t);
        while t >= t_min
            lam1 = lam + t * d;
            if isequal(lam1, lam), break; end          % below its rounding
            u1 = min(max(u0 - B.' * lam1, lb), ub);
            F1 = B * u1 - c;
            nF1 = norm(F1);
            g1 = 0.5 * (u1 - u0).' * (u1 - u0) + lam1.' * F1;
            % Armijo ascent, or (a rounding guard) a smaller ||F|| with g
            % lower by no more than its rounding level
            if isfinite(g1) && (g1 >= g0 + 1e-4 * min(t, 1) * slope || ...
                    (g1 >= g0 - 1e-13 * max(1, abs(g0)) && nF1 < nF))
                acc = true;
                break;
            end
            t = t / 2;
        end
        if acc, break; end
        if ~newton, break; end
    end
    if ~acc, break; end
    lam = lam1;
end
v = u0 - B.' * lam;
u = min(max(v, lb), ub);
F = B * u - c;
fr = v >= lb & v <= ub & lb < ub;                      % free (closed)
if norm(F) > tolF && any(fr)                           % primal, on the face
    BF = B(:, fr);
    r = c - BF * u_r(fr);
    if ~all(fr), r = r - B(:, ~fr) * u(~fr); end
    s = svd(BF);
    [~, ~, V] = svd(BF);
    N = V(:, sum(s > max(size(BF)) * eps * max([s; 0])) + 1:end);
    u1 = u;
    u1(fr) = u_r(fr) + helpers_('pinv', BF) * r + ...
             N * (N.' * (u0(fr) - u_r(fr)));
    u1 = min(max(u1, lb), ub);
    F1 = B * u1 - c;
    if norm(F1) < norm(F), u = u1; F = F1; end
end
if norm(F) <= 1e-6 * s_u, return; end                  % verified by caller
ok = false;
reason = sprintf('dual Newton did not converge (||B*u - c||_2 = %s)', ...
                 helpers_('fmt', norm(B * u - c)));
end

function t = exact_step_(v, w, lb, ub, p)
% maximizer t > 0 of the concave phi(t) = g(lambda + t*d), phi'(0) = p > 0:
% with z(t) = v - t*w (w = B'*d), phi'(t) = p + w'*(clip(z(t)) - clip(v))
% is continuous, nonincreasing and linear between the breakpoints (z_i at
% a finite lb_i < ub_i; a fixed lb_i = ub_i has none). A bisection over the
% sorted breakpoints, with phi' evaluated exactly, finds the piece of the
% root, on which phi'' = -sum(w_i^2) over the i free there is computed
% exactly and the linear equation solved; t <= t_cap (beyond it, the
% breakpoints are dropped) and a numerically empty piece is stepped over
% (Inf: none found); breakpoints of components of w within the rounding
% of the product are dropped as well (see mv below), so that a genuine
% nearby breakpoint of such a component can be missed
t = Inf;
if ~(p > 0 && isfinite(p)), return; end
mw = max(abs(w));
if ~(mw > 0), return; end
t_cap = min(1e300 / mw, realmax);                      % |t*w| <= 1e300
u_c = min(max(v, lb), ub);
% movable; a component of w = B'*d within the rounding of the product
% (B has orthonormal rows: about eps*||d|| = eps*||w||) has no meaningful
% breakpoint: crossing one at t ~ 1e15 (GNU Octave's LAPACK, a feasible
% set of one point, two equal columns of B rounded 3e-16 apart) ran
% lambda to 1e15 and dual Newton into a stall
mv = abs(w) > 8 * eps * norm(w) & lb < ub;
il = mv & isfinite(lb); iu = mv & isfinite(ub);
T = [(v(il) - lb(il)) ./ w(il); (v(iu) - ub(iu)) ./ w(iu)];
T = unique(T(T > 0 & T <= t_cap & isfinite(T)));       % sorted, ties merged
lo = 0; hi = numel(T) + 1;                             % phi'(T(lo)) > 0
while hi - lo > 1                                      % phi'(T(hi)) <= 0
    j = floor((lo + hi) / 2);
    if p + w.' * (min(max(v - T(j) * w, lb), ub) - u_c) > 0
        lo = j;
    else
        hi = j;
    end
end
t0 = 0; p0 = p;
if lo > 0
    t0 = T(lo);
    p0 = p + w.' * (min(max(v - t0 * w, lb), ub) - u_c);
end
last = hi > numel(T);                                  % the last piece
if ~last
    t1 = T(hi); tm = (t0 + t1) / 2;
else
    t1 = t_cap; tm = min(t0 + max(1, t0), t_cap);
end
if ~(tm > t0 && tm < t1)                               % numerically empty
    if ~last, t = t1; end
    return;
end
z = v - tm * w;
k = sum(w(z > lb & z < ub) .^ 2);                      % -phi'' on the piece
if k > 0
    t = min(t0 + p0 / k, t1);
elseif ~last
    t = t1;
end
end
% an extra line to even the total number
