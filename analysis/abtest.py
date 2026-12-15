"""Statistics for a randomized experiment: sample-ratio check, balance, effects with CIs, power."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, test_proportions_2indep


def srm_check(counts):
    """Sample ratio mismatch: chi-square of arm sizes against an equal split. Low p = broken randomization."""
    counts = np.asarray(list(counts), dtype=float)
    return stats.chisquare(counts).pvalue


def balance(df, arm_col, control, covariates):
    """Standardized mean difference of each pre-treatment covariate, each arm vs control.
    |SMD| under 0.1 is the usual bar for 'balanced'."""
    c = df[df[arm_col] == control]
    rows = []
    for arm in sorted(set(df[arm_col]) - {control}):
        t = df[df[arm_col] == arm]
        for cov in covariates:
            pooled_sd = np.sqrt((t[cov].var() + c[cov].var()) / 2)
            smd = (t[cov].mean() - c[cov].mean()) / pooled_sd if pooled_sd else 0.0
            rows.append({'arm': arm, 'covariate': cov, 'smd': smd})
    return pd.DataFrame(rows)


def two_proportions(x_t, n_t, x_c, n_c, alpha=0.05):
    """Treatment minus control for a 0/1 metric: absolute diff, its CI (Newcombe score), relative lift, p."""
    p_t, p_c = x_t / n_t, x_c / n_c
    lo, hi = confint_proportions_2indep(x_t, n_t, x_c, n_c, method='newcomb', alpha=alpha)
    p = test_proportions_2indep(x_t, n_t, x_c, n_c, method='wald').pvalue
    return {'treatment': p_t, 'control': p_c, 'diff': p_t - p_c, 'ci_low': lo, 'ci_high': hi,
            'lift': (p_t - p_c) / p_c if p_c else np.nan, 'p_value': p}


def mean_difference(t, c, n_boot=2000, alpha=0.05, seed=0):
    """Difference in means for a skewed metric (spend): Welch t-test p and a bootstrap percentile CI."""
    t, c = np.asarray(t, float), np.asarray(c, float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):  # mean of a resample = bincount weights, much faster than indexing 20k rows
        boots[i] = (np.bincount(rng.integers(0, len(t), len(t)), minlength=len(t)) @ t / len(t)
                    - np.bincount(rng.integers(0, len(c), len(c)), minlength=len(c)) @ c / len(c))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {'treatment': t.mean(), 'control': c.mean(), 'diff': t.mean() - c.mean(),
            'ci_low': lo, 'ci_high': hi, 'p_value': stats.ttest_ind(t, c, equal_var=False).pvalue}


def holm(p_values):
    """Holm-adjusted p-values for several comparisons against one control."""
    return multipletests(p_values, method='holm')[1]


def minimum_detectable_lift(p_control, n_per_arm, alpha=0.05, power=0.8):
    """Smallest relative lift in a rate this experiment could detect with the given power."""
    h = NormalIndPower().solve_power(nobs1=n_per_arm, alpha=alpha, power=power, ratio=1.0)
    # invert Cohen's h: h = 2*asin(sqrt(p1)) - 2*asin(sqrt(p0))
    p_t = np.sin(np.arcsin(np.sqrt(p_control)) + h / 2) ** 2
    assert abs(proportion_effectsize(p_t, p_control) - h) < 1e-9
    return p_t / p_control - 1
