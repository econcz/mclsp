function [res, model] = clsp_ttest(model, varargin)
%CLSP_TTEST Bootstrap or Monte Carlo t-test of the NRMSE.
%     [res, model] = clsp_ttest(model, 'sample_size', 50, 'seed', [], 'distribution', 'normal', ...
%                               'partial', false, 'simulate', false)
%
%   Performs bootstrap or Monte Carlo t-tests on the NRMSE statistic: it
%   either (a) resamples residuals via a nonparametric bootstrap to generate
%   an empirical NRMSE sample, or (b) produces synthetic right-hand side
%   vectors b from a given distribution and re-estimates the model with the
%   fitted settings. It then runs a one-sample t-test of whether the mean of
%   the resampled or simulated NRMSE values equals the observed NRMSE (see
%   Diagnostics).
%
%   'sample_size' is the size of the sample under H0 (a whole number >= 2).
%   'seed' overrides the stored seed (123456789); the generator is seeded
%   with rng(seed) for every call and its previous state is restored
%   afterwards. 'distribution' is used only if 'simulate' is true: one of
%   'normal' (default), 'uniform' (on [-1, 1]) and 'laplace' (standard).
%   With 'partial', true, the test is run on the partial NRMSE: during
%   simulation, the C-block entries are preserved and the M-block entries
%   are simulated; the bootstrap resamples the model-row residual e_M = b_M
%   - M*x. Without M rows, a warning is issued and the full NRMSE is used.
%   The sample is stored in model.nrmse_ttest.
%
%   Returns:
%
%   a struct res: p_one_left (P(nrmse <= null mean)), p_one_right (P(nrmse
%   >= null mean)), p_two_sided, nrmse (observed value), mean_null, std_null
%   and failures (number of failed refits, 0 for the bootstrap), and the
%   model with the sample stored. The p-values are NaN (with one warning) if
%   the observed NRMSE or the null sample is not finite (sd(b) = 0, or
%   sd(b_M) = 0 for 'partial', true; mean_null and std_null are then NaN for
%   a non-finite null sample) or if the null sample has zero variance. An
%   mclsp:input error is raised for an invalid 'sample_size' or
%   'distribution'.
%
%   Example:
%     % AP (TM) 3 x 3 with known totals and five noisy known cells, x >= 0
%     X = [2 1 1; 0 3 2; 1 2 3]; Xt = X'; cells = [1 3 5 7 9]; I = eye(9);
%     b = [sum(X, 2); sum(X, 1)'; Xt(cells)' + [0.2; -0.1; 0.1; 0; -0.2]];
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, 'M', I(cells, :), ...
%                  'b', b, 'bounds', [0 Inf]);
%     res = clsp_ttest(model, 'sample_size', 30, 'seed', 1, 'partial', true);
%     disp(round([res.nrmse, res.mean_null, res.p_two_sided], 4))
%
%   See also CLSP, CLSP_CORR.
o = opts_(struct('sample_size', 50, 'seed', [], 'distribution', 'normal', ...
                 'partial', false, 'simulate', false, 'reset', false), ...
          varargin, 'clsp_ttest');
helpers_('fitted', model, 'ttest');
n_s = o.sample_size;
if ~(isnumeric(n_s) && isscalar(n_s) && isreal(n_s) && isfinite(n_s) && ...
        n_s >= 2 && n_s <= 2^31 - 1 && n_s == round(n_s))   % as pyclsp
    error('mclsp:input', 'sample_size must be an integer >= 2, got %s.', ...
          helpers_('show', n_s));
end
if ~isempty(o.seed)
    helpers_('seed', o.seed);
    model.seed = o.seed;
end
for f = {'partial', 'simulate', 'reset'}
    helpers_('flag', o.(f{1}), f{1});
end
if ~(ischar(o.distribution) && size(o.distribution, 1) <= 1)
    error('mclsp:input', 'Unsupported distribution: %s.', ...
          helpers_('show', o.distribution));
end
switch lower(o.distribution)
    case 'normal',  dist = @(n) randn(n, 1);
    case 'uniform', dist = @(n) 2 * rand(n, 1) - 1;
    case 'laplace', dist = @(n) log(rand(n, 1)) - log(rand(n, 1));
    otherwise
        error('mclsp:input', 'Unsupported distribution: %s.', o.distribution);
end
k = model.C_idx(1); n = model.C_idx(2);
partial = logical(o.partial);
if partial && size(model.A, 1) == k
    warning('mclsp:warn', ['No M-block present in A; falling back to full ' ...
            'NRMSE t-test.']);
    partial = false;
end
state = rng;                                           % restored afterwards,
restore = onCleanup(@() rng(state));                   %#ok<NASGU> also on error
rng(model.seed);
rows = (k + 1):numel(model.b);
model.nrmse_ttest = NaN(n_s, 1);
fails = {};
if ~o.simulate                                         % bootstrap
    if ~partial
        r_all = model.A * model.z - model.b;
        b = model.b;
    else
        r_all = model.b(rows) - model.A(rows, 1:n) * model.z(1:n);
        b = model.b(rows);
    end
    for q = 1:n_s
        boot = r_all(randi(numel(r_all), numel(r_all), 1));
        model.nrmse_ttest(q) = helpers_('nrmse', boot, b);
    end
else                                                   % Monte Carlo
    tmp = model;
    for q = 1:n_s
        if ~partial
            tmp.b = dist(numel(model.b));
        else
            tmp.b = [model.b(1:k); dist(numel(rows))];
        end
        [tmp, fail] = refit_(tmp, model);
        if ~partial
            model.nrmse_ttest(q) = tmp.nrmse;
        else
            model.nrmse_ttest(q) = tmp.nrmse_partial;
        end
        if ~isempty(fail), fails{end + 1} = fail; end  %#ok<AGROW>
    end
end
model.nrmse_ttest_failures = numel(fails);
if ~isempty(fails)
    warning('mclsp:warn', 'ttest(): %d of %d refits failed (%s)', ...
            numel(fails), n_s, strjoin(unique(fails), '; '));
end
% Return the t-test (NaN p-values if undefined)
if ~partial, nrmse = model.nrmse; else, nrmse = model.nrmse_partial; end
s = model.nrmse_ttest;
fin = all(isfinite(s));
if fin, mean_null = mean(s); std_null = std(s);
else, mean_null = NaN; std_null = NaN; end
if ~(fin && isfinite(nrmse))
    warning('mclsp:warn', ['The NRMSE is not finite (sd(b) = 0); p-values ' ...
            'are undefined (nan).']);
    p_left = NaN; p_right = NaN; p_two = NaN;
elseif std_null > 0
    t = (nrmse - mean_null) / (std_null / sqrt(n_s));
    p_left = tcdf_(t, n_s - 1);
    p_right = 1 - p_left;
    p_two = 2 * tcdf_(-abs(t), n_s - 1);
else
    warning('mclsp:warn', ['The null NRMSE sample has zero variance; ' ...
            'p-values are undefined (nan).']);
    p_left = NaN; p_right = NaN; p_two = NaN;
end
res = struct('p_one_left', p_left, 'p_one_right', p_right, ...
             'p_two_sided', p_two, 'nrmse', nrmse, 'mean_null', mean_null, ...
             'std_null', std_null, 'failures', model.nrmse_ttest_failures);
end

function p = tcdf_(t, df)
% cdf of Student's t (the regularized incomplete beta function, base MATLAB)
tail = 0.5 * betainc(df / (df + t^2), df / 2, 0.5);
if t >= 0, p = 1 - tail; else, p = tail; end
end
