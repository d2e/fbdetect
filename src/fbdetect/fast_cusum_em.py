"""
Vectorized version of the CUSUM+EM detector for longer series (uses prefix
sums instead of a per-split Python loop, so it stays fast even on
thousands of points).
"""
import numpy as np
from scipy import stats


def fast_two_segment_loglik_all_splits(x, min_size=5):
    """
    For every possible split point t in [min_size, n-min_size], compute the
    two-segment Gaussian log-likelihood in O(n) total using prefix sums,
    instead of O(n) per split (O(n^2) total) like the naive loop version.
    """
    n = len(x)
    cumsum = np.concatenate([[0], np.cumsum(x)])
    cumsum_sq = np.concatenate([[0], np.cumsum(x ** 2)])

    ts = np.arange(min_size, n - min_size)

    # Left segment [0, t)
    n_l = ts
    sum_l = cumsum[ts]
    sumsq_l = cumsum_sq[ts]
    mean_l = sum_l / n_l
    ss_l = sumsq_l - n_l * mean_l ** 2  # sum of squared deviations

    # Right segment [t, n)
    n_r = n - ts
    sum_r = cumsum[n] - cumsum[ts]
    sumsq_r = cumsum_sq[n] - cumsum_sq[ts]
    mean_r = sum_r / n_r
    ss_r = sumsq_r - n_r * mean_r ** 2

    sigma2 = np.maximum((ss_l + ss_r) / n, 1e-8)
    ll = (
        -0.5 * n * np.log(2 * np.pi * sigma2)
        - 0.5 * (ss_l + ss_r) / sigma2
    )
    best_idx_local = np.argmax(ll)
    return ts[best_idx_local], ll[best_idx_local]


def likelihood_ratio_test(series, change_point, alpha=0.01):
    n = len(series)
    left, right = series[:change_point], series[change_point:]
    mu0 = series.mean()
    sigma2_0 = max(((series - mu0) ** 2).mean(), 1e-8)
    ll0 = -0.5 * n * np.log(2 * np.pi * sigma2_0) - 0.5 * np.sum(
        (series - mu0) ** 2
    ) / sigma2_0
    mu_l, mu_r = left.mean(), right.mean()
    sigma2_1 = max(
        np.concatenate([(left - mu_l) ** 2, (right - mu_r) ** 2]).mean(), 1e-8
    )
    ll1 = (
        -0.5 * n * np.log(2 * np.pi * sigma2_1)
        - 0.5 * np.sum((left - mu_l) ** 2) / sigma2_1
        - 0.5 * np.sum((right - mu_r) ** 2) / sigma2_1
    )
    lr_stat = 2 * (ll1 - ll0)
    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)
    return p_value < alpha, p_value, lr_stat


def fast_cusum_em_detect(series, alpha=0.01, min_size=5):
    x = series.values if hasattr(series, "values") else np.asarray(series)
    idx, _ = fast_two_segment_loglik_all_splits(x, min_size=min_size)
    is_sig, p_value, lr_stat = likelihood_ratio_test(x, idx, alpha)
    return {
        "change_point": int(idx) if is_sig else None,
        "p_value": p_value,
        "lr_statistic": lr_stat,
        "significant": is_sig,
    }
