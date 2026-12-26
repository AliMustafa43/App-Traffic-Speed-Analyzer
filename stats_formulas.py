"""stats_formulas.py — Explicit MA301 textbook formulas using basic NumPy sums/means (t.ppf & poisson.pmf only)."""

import numpy as np
from scipy.stats import poisson, t

RANDOM_SEED = 42


def descriptive_and_sla_summary(delays_ms, sla_threshold_ms: float, sla_target_pct: float = 95.0) -> dict:
    """
    MA301 Topic: Descriptive Statistics & Empirical Probability Rules.
    Formula: y_bar = (1/N)∑y_i, s = sqrt(∑(y_i - y_bar)^2/(N-1)), P(delay > T) = B/N, Compliance = 1 - B/N.
    Inputs/Outputs: 1D delays (ms), SLA cutoff T, target % -> dict of mean, median, s, target_delay, SLA rates.
    Guard: Returns safe zeros if N == 0 and std_dev = 0.0 if N < 2.
    """
    y = np.asarray(delays_ms, dtype=float)
    y = y[np.isfinite(y)]
    n = int(y.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "std_dev": 0.0, "target_delay": 0.0,
                "breach_count": 0, "p_breach": 0.0, "compliance_pct": 0.0}

    mean = float(np.sum(y) / n)
    median = float(np.median(y))
    std_dev = float(np.sqrt(np.sum((y - mean) ** 2) / (n - 1))) if n >= 2 else 0.0
    target_delay = float(np.percentile(y, sla_target_pct))
    breach_count = int(np.sum(y > sla_threshold_ms))
    p_breach = float(breach_count / n)
    return {"n": n, "mean": mean, "median": median, "std_dev": std_dev, "target_delay": target_delay,
            "breach_count": breach_count, "p_breach": p_breach, "compliance_pct": float((1.0 - p_breach) * 100.0)}


def poisson_check(window_counts) -> dict:
    """
    MA301 Topic: Discrete Distributions — Poisson Arrival Rate & Expected Frequencies.
    Formula: lambda_hat = (1/W)∑x_j, s_x^2 = ∑(x_j - x_bar)^2/(W-1), E_x = W * poisson.pmf(x, lambda_hat).
    Inputs/Outputs: 1D counts across ALL W windows (incl. zeros) -> rate, variance, ratio, observed/expected bins.
    Guard: Guards W == 0, W < 2, and lambda_hat == 0; bins integers cleanly when lambda_hat > 20.
    """
    x = np.asarray(window_counts, dtype=float)
    x = np.rint(x[np.isfinite(x)]).astype(int)
    w = int(x.size)
    if w == 0:
        return {"w": 0, "zero_windows": 0, "lambda_hat": 0.0, "variance": 0.0, "vmr_ratio": 0.0,
                "is_binned": False, "labels": [], "observed": [], "expected": []}

    lam = float(np.sum(x) / w)
    var = float(np.sum((x - lam) ** 2) / (w - 1)) if w >= 2 else 0.0
    ratio = float(var / lam) if lam > 0.0 else 0.0
    upper_k = max(int(np.max(x)), int(np.ceil(lam + 4.0 * np.sqrt(max(lam, 1.0)))), 1)

    if lam <= 20.0:
        ks = np.arange(0, upper_k + 1)
        labels = [str(int(k)) for k in ks]
        observed = [int(np.sum(x == k)) for k in ks]
        expected = (w * poisson.pmf(ks, lam)).tolist()
        is_binned = False
    else:
        min_k = max(0, min(int(np.min(x)), int(np.floor(lam - 4.0 * np.sqrt(lam)))))
        step = max(2, int(np.ceil((upper_k - min_k + 1) / 18)))
        labels, observed, expected = [], [], []
        for start in range(min_k, upper_k + 1, step):
            ks = np.arange(start, start + step)
            labels.append(f"{start}–{start + step - 1}")
            observed.append(int(np.sum((x >= start) & (x < start + step))))
            expected.append(float(w * np.sum(poisson.pmf(ks, lam))))
        is_binned = True

    return {"w": w, "zero_windows": int(np.sum(x == 0)), "lambda_hat": lam, "variance": var,
            "vmr_ratio": ratio, "is_binned": is_binned, "labels": labels, "observed": observed, "expected": expected}


def clt_simulation(delays_ms, sample_size_n: int = 30, num_trials: int = 1000, seed: int = RANDOM_SEED) -> dict:
    """
    MA301 Topic: Sampling Distribution & Central Limit Theorem (CLT).
    Formula: x_bar_r = (1/n)∑y_{r,i}, Empirical SE = std(x_bar_r, ddof=1), Theoretical SE = s / sqrt(n).
    Inputs/Outputs: 1D delays (ms), sample size n, M=1000 trials -> sample_means, empirical_se, theoretical_se.
    Guard: Guards N == 0 and ensures n >= 1 and num_trials >= 2.
    """
    y = np.asarray(delays_ms, dtype=float)
    y = y[np.isfinite(y)]
    n_obs, n, m_trials = int(y.size), max(int(sample_size_n), 1), max(int(num_trials), 2)
    if n_obs == 0:
        return {"n": n, "sample_means": np.array([]), "mean_of_means": 0.0, "empirical_se": 0.0, "theoretical_se": 0.0}

    y_bar = float(np.sum(y) / n_obs)
    s = float(np.sqrt(np.sum((y - y_bar) ** 2) / (n_obs - 1))) if n_obs >= 2 else 0.0
    idx = np.random.default_rng(seed).integers(0, n_obs, size=(m_trials, n))
    sample_means = np.sum(y[idx], axis=1) / float(n)
    mean_of_means = float(np.sum(sample_means) / m_trials)
    empirical_se = float(np.sqrt(np.sum((sample_means - mean_of_means) ** 2) / (m_trials - 1)))
    return {"n": n, "sample_means": sample_means, "mean_of_means": mean_of_means,
            "empirical_se": empirical_se, "theoretical_se": float(s / np.sqrt(n))}


def t_confidence_interval(delays_ms, confidence_level: float = 0.95) -> dict:
    """
    MA301 Topic: Interval Estimation — Student's t Confidence Interval (unknown population sigma).
    Formula: y_bar ± t_{alpha/2, N-1} * (s / sqrt(N)), alpha = 1 - C.
    Inputs/Outputs: 1D delays (ms), confidence level C -> mean, s, se, t_crit, margin_of_error, low, high.
    Guard: Guards N < 2 without division by zero.
    """
    y = np.asarray(delays_ms, dtype=float)
    y = y[np.isfinite(y)]
    n = int(y.size)
    if n < 2:
        val = float(y[0]) if n == 1 else 0.0
        return {"n": n, "mean": val, "s": 0.0, "se": 0.0, "t_crit": 0.0, "margin_of_error": 0.0, "low": val, "high": val}

    mean = float(np.sum(y) / n)
    s = float(np.sqrt(np.sum((y - mean) ** 2) / (n - 1)))
    se = float(s / np.sqrt(n))
    t_crit = float(t.ppf(1.0 - (1.0 - confidence_level) / 2.0, df=n - 1))
    moe = float(t_crit * se)
    return {"n": n, "mean": mean, "s": s, "se": se, "t_crit": t_crit, "margin_of_error": moe,
            "low": float(mean - moe), "high": float(mean + moe)}


def simple_linear_regression(x_counts, y_delays, sla_threshold_ms: float, confidence_level: float = 0.95) -> dict:
    """
    MA301 Topic: Simple Linear Regression (OLS), Correlation r, Mean Response CI & Single-Window PI.
    Formula: b1 = S_xy/S_xx, b0 = y_bar - b1*x_bar, SSE = ∑e_i^2, s = sqrt(SSE/(m-2)), R^2 = 1 - SSE/S_yy.
    Inputs/Outputs: Window counts & delays across m windows -> OLS fit, 100-pt CI/PI bands, in-range SLA crossings.
    Guard: Requires m >= 3 and S_xx > 0; evaluates strictly inside [min(x), max(x)] (zero extrapolation).
    """
    x_raw, y_raw = np.asarray(x_counts, dtype=float), np.asarray(y_delays, dtype=float)
    k = min(x_raw.size, y_raw.size)
    mask = np.isfinite(x_raw[:k]) & np.isfinite(y_raw[:k])
    x, y = x_raw[:k][mask], y_raw[:k][mask]
    m = int(x.size)
    if m <= 2 or float(np.sum((x - np.sum(x) / m) ** 2)) <= 1e-12:
        return {"is_valid": False, "m": m, "x_min": 0.0, "x_max": 0.0, "b0": 0.0, "b1": 0.0, "r": 0.0,
                "r_squared": 0.0, "sse": 0.0, "s": 0.0, "t_crit": 0.0, "y_hat": np.array([]), "residuals": np.array([]),
                "x_grid": np.array([]), "y_grid_hat": np.array([]), "ci_low": np.array([]), "ci_high": np.array([]),
                "pi_low": np.array([]), "pi_high": np.array([]), "trend_already_above": False,
                "trend_cross_x": None, "pi_already_above": False, "pi_cross_x": None}

    x_bar, y_bar = float(np.sum(x) / m), float(np.sum(y) / m)
    s_xx, s_yy = float(np.sum((x - x_bar) ** 2)), float(np.sum((y - y_bar) ** 2))
    s_xy = float(np.sum((x - x_bar) * (y - y_bar)))
    b1 = float(s_xy / s_xx)
    b0 = float(y_bar - b1 * x_bar)
    y_hat = b0 + b1 * x
    residuals = y - y_hat
    sse = float(np.sum(residuals ** 2))
    s = float(np.sqrt(sse / (m - 2)))
    r_squared = float(np.clip(1.0 - (sse / s_yy), 0.0, 1.0)) if s_yy > 1e-12 else 0.0
    r = float(np.sign(b1) * np.sqrt(r_squared))

    x_min, x_max = float(np.min(x)), float(np.max(x))
    x_grid = np.linspace(x_min, x_max, 100)
    y_grid_hat = b0 + b1 * x_grid
    t_crit = float(t.ppf(1.0 - (1.0 - confidence_level) / 2.0, df=m - 2))
    dist_term = (1.0 / m) + ((x_grid - x_bar) ** 2) / s_xx
    ci_half, pi_half = t_crit * s * np.sqrt(dist_term), t_crit * s * np.sqrt(1.0 + dist_term)
    pi_high = y_grid_hat + pi_half

    trend_already_above = bool(np.min(y_grid_hat) >= sla_threshold_ms)
    cand_x = (sla_threshold_ms - b0) / b1 if b1 > 0.0 else -1.0
    trend_cross_x = float(cand_x) if (b1 > 0.0 and not trend_already_above and x_min <= cand_x <= x_max) else None
    pi_already_above = bool(np.min(pi_high) >= sla_threshold_ms) or bool(b1 >= 0.0 and pi_high[0] >= sla_threshold_ms)
    pi_hits = x_grid[pi_high >= sla_threshold_ms] if (b1 >= 0.0 and not pi_already_above) else np.array([])
    pi_cross_x = float(pi_hits[0]) if pi_hits.size > 0 else None

    return {"is_valid": True, "m": m, "x_min": x_min, "x_max": x_max, "b0": b0, "b1": b1, "r": r,
            "r_squared": r_squared, "sse": sse, "s": s, "t_crit": t_crit, "y_hat": y_hat, "residuals": residuals,
            "x_grid": x_grid, "y_grid_hat": y_grid_hat, "ci_low": y_grid_hat - ci_half, "ci_high": y_grid_hat + ci_half,
            "pi_low": y_grid_hat - pi_half, "pi_high": pi_high, "trend_already_above": trend_already_above,
            "trend_cross_x": trend_cross_x, "pi_already_above": pi_already_above, "pi_cross_x": pi_cross_x}
