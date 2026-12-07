function [res, model] = clsp_ttest(model, varargin)
%CLSP_TTEST Bootstrap or Monte Carlo t-test of the NRMSE.
%   [RES, MODEL] = CLSP_TTEST(MODEL, 'Name', Value, ...) either (a)
%   resamples the residuals by a nonparametric bootstrap to generate an
%   empirical NRMSE sample, or (b) produces synthetic right-hand sides b
%   from a given distribution and re-estimates the model, and then runs a
%   one-sample t-test of whether the mean of the resampled or simulated
%   NRMSE values equals the observed NRMSE.
%
%   Syntax
%
%     [res, model] = clsp_ttest(model)
%     [res, model] = clsp_ttest(model, 'sample_size', 50, 'seed', [], ...
%                               'distribution', 'normal', ...
%                               'partial', false, 'simulate', false, ...
%                               'reset', false)
%
%   Arguments
%
%     model : struct
%       A fitted model (else an mclsp:input error, "ttest() requires a
%       fitted model.").
%
%     'sample_size' : integer, default = 50
%       Size B of the sample under H0, a whole number >= 2 (at most
%       2^31 - 1, as pyclsp; else an mclsp:input error, "sample_size must
%       be an integer >= 2, got ....").
%
%     'seed' : integer or [], default = []
%       Overrides the stored seed (123456789), an integer in
%       [0, 2^32 - 1]; the generator is seeded with rng(seed) for every
%       call and its previous state is restored afterward (also after an
%       error).
%
%     'distribution' : char, default = 'normal'
%       Used only if 'simulate' is true: 'normal' (standard), 'uniform'
%       (on (-1, 1)) or 'laplace' (standard, scale 1); else an mclsp:input
%       error ("Unsupported distribution: ....").
%
%     'partial' : logical, default = false
%       If true, the test is run on the partial NRMSE of the M rows: the
%       simulation keeps the C-block entries of b and simulates the M-block
%       entries; the bootstrap resamples the model-row residual
%       e_M = b_M - M*x. Without M rows, a warning is issued and the full
%       NRMSE is used.
%
%     'simulate' : logical, default = false
%       If true, a parametric Monte Carlo simulation (sample_size refits,
%       with the fitted settings, cond_tolerance included, and the solver
%       of the fit, as in CLSP_CORR) is used instead of the bootstrap.
%       Failed refits (Step 1 not converged, Step 2 fallback) are counted
%       and reported by one summary warning.
%
%     'reset' : logical, default = false
%       Accepted for API parity: the sample is recomputed on every call
%       (pyclsp and rclsp cache it by its settings) and stored in
%       model.nrmse_ttest; with the same seed, a repeated call gives the
%       same sample.
%
%   Details
%
%   The bootstrap (default) resamples the fitted residuals with
%   replacement; their expected sum of squares equals the observed one, so
%   the null mean is close to the observed NRMSE by construction, and the
%   test checks the resampling variability, not the goodness of fit. The
%   simulation replaces b (or only b_M, with 'partial', true) by draws
%   from the given distribution and re-estimates the model; it tests
%   whether the observed NRMSE equals the mean NRMSE of a pure-noise
%   right-hand side. The statistic is t = (NRMSE - mean) / (sd/sqrt(B)),
%   df = B - 1. The test compares the observed value with the mean of the
%   sampled values, not with their spread; its denominator is the Monte
%   Carlo standard error, which shrinks as sample_size grows, so the
%   p-values are descriptive.
%
%   Returns
%
%   RES, a struct:
%     p_one_left - the left-tail p-value P(T <= t), T ~ t(B - 1), small if
%       nrmse < null mean
%     p_one_right - the right-tail p-value P(T >= t), small if
%       nrmse > null mean (computed from the upper tail, not as
%       1 - p_one_left, which is 0 for a large t)
%     p_two_sided - the two-sided p-value 2*P(T >= |t|)
%     nrmse - the observed value (nrmse or nrmse_partial)
%     mean_null, std_null - the mean and the (sample) standard deviation
%       of the null sample
%     failures - the number of failed refits ('simulate', true; 0 for the
%       bootstrap)
%   MODEL, the model with the sample stored in nrmse_ttest (and the count
%   in nrmse_ttest_failures; a given seed is stored in seed).
%
%   Warnings and troubleshooting
%
%   - "ttest(): <N> of <S> refits failed (<reasons>)". Refits of the
%     simulation had a Step 1 that did not converge or a Step 2 fallback;
%     counted in failures, their NRMSE values are still included in the
%     null sample. The causes are those of the warnings of CLSP.
%   - "No M-block present in A; falling back to full NRMSE t-test."
%     'partial', true for a model without model rows. Use 'partial',
%     false.
%   - "The NRMSE is not finite (sd(b) = 0); p-values are undefined (nan)."
%     The observed NRMSE or a value of the null sample is Inf, i.e.
%     sd(b) = 0 (sd(b_M) = 0 for 'partial', true); the p-values are NaN,
%     and so are mean_null and std_null if the null sample is not finite.
%     This is expected for a constant right-hand side; use residual
%     instead of the normalized statistics.
%   - "The null NRMSE sample has zero variance; p-values are undefined
%     (nan)." All values of the (finite) null sample are equal, e.g. for
%     an exact fit, so no t-statistic exists. Check the model; no test is
%     possible.
%
%   Limitations
%
%   The t-tests are heuristic diagnostics (see Limitations in CLSP); the
%   samples differ from those of pyclsp and rclsp (MATLAB's rng).
%
%   References
%
%   Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular
%   Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems.
%   Mathematics, 13(21), 3476. https://doi.org/10.3390/math13213476
%
%   Examples
%
%     % AP (TM) 3 x 3 with known totals and five noisy known cells, x >= 0
%     X = [2 1 1; 0 3 2; 1 2 3]; Xt = X'; cells = [1 3 5 7 9]; I = eye(9);
%     b = [sum(X, 2); sum(X, 1)'; Xt(cells)' + [0.2; -0.1; 0.1; 0; -0.2]];
%     model = clsp('problem', 'ap', 'm', 3, 'p', 3, 'M', I(cells, :), ...
%                  'b', b, 'bounds', [0 Inf]);
%     res = clsp_ttest(model, 'sample_size', 30, 'seed', 1, ...
%                      'partial', true);                % bootstrap
%     disp(round([res.nrmse, res.mean_null, res.p_two_sided], 4))
%     res = clsp_ttest(model, 'sample_size', 20, 'seed', 1, ...
%                      'partial', true, 'simulate', true, ...
%                      'distribution', 'laplace');     % 20 refits
%     disp(round([res.mean_null, res.p_two_sided], 4))
%
%   See also CLSP, CLSP_CORR, CLSP_CV_ALPHA, CLSP_SUMMARY.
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
state = rng;                                           % restored afterward,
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
    p_right = tcdf_(-t, n_s - 1);                      % P(T >= t), not
                                                       % 1 - p_left (0 for a
                                                       % large t)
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
% an extra line to even the total number
