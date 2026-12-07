function opts = lp_opts_(varargin)
% LP_OPTS_ optimoptions of linprog for the linear programs of the polishes:
% the dual simplex method (HiGHS in recent MATLAB releases, as scipy's
% linprog(method="highs") in pyclsp and highs in rclsp), silent, with the
% given name-value pairs (e.g. the feasibility tolerances). Options that a
% release does not know are left at their defaults.
opts = optimoptions('linprog', 'Display', 'off');
try
    opts = optimoptions(opts, 'Algorithm', 'dual-simplex');
catch
end
for k = 1:2:numel(varargin)
    try
        opts = optimoptions(opts, varargin{k}, varargin{k + 1});
    catch
    end
end
end
