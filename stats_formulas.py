"""
stats_formulas.py — Normal Distribution and reverse Z-score calculations.

Simple, readable probability and statistics functions for the
Food Delivery 95% Guarantee Calculator:
- Training mean (mu) and sample standard deviation (sigma)
- Reverse Z-score delivery promise: T = mu + z * sigma (rounded up)
- Theoretical Normal late probability: P(X > rounded_promise)
- Empirical validation late probability: share of actual orders > rounded_promise
- Normal Q-Q plot coordinates for visually checking normality
"""

import math
import numpy as np
from scipy.stats import norm, probplot


def calculate_normal_parameters(training_times) -> dict:
    """
    Calculate the mean (mu) and sample standard deviation (sigma, ddof=1)
    from training delivery times only.
    """
    values = np.asarray(training_times, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)

    if n < 2:
        raise ValueError("At least 2 training delivery records are needed to compute mean and standard deviation.")

    mu = float(np.mean(values))
    sigma = float(np.std(values, ddof=1))

    if sigma <= 0.0:
        raise ValueError("Training delivery times have zero variation (standard deviation is 0).")

    return {
        "n": n,
        "mu": mu,
        "sigma": sigma,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
    }


def calculate_delivery_promise(mu: float, sigma: float, target_probability: float) -> dict:
    """
    Use the reverse Z-score formula to find the delivery-time promise:
        z = norm.ppf(p)
        T = mu + z * sigma
    Then round T up to the next whole minute so customers see a clean promise
    without increasing the theoretical late risk.
    """
    if not (0.0 < target_probability < 1.0):
        raise ValueError("Target probability must be strictly between 0 and 1.")
    if sigma <= 0.0:
        raise ValueError("Standard deviation must be positive.")

    z_score = float(norm.ppf(target_probability))
    exact_promise = float(mu + z_score * sigma)
    rounded_promise = int(math.ceil(exact_promise))

    return {
        "target_probability": float(target_probability),
        "target_on_time_pct": float(target_probability * 100.0),
        "target_late_rate": float(1.0 - target_probability),
        "target_late_pct": float((1.0 - target_probability) * 100.0),
        "z_score": z_score,
        "exact_promise": exact_promise,
        "rounded_promise": rounded_promise,
    }


def calculate_predicted_late_rate(rounded_promise: float, mu: float, sigma: float) -> float:
    """
    Calculate the theoretical Normal probability that a delivery arrives late
    (strictly greater than the rounded promise):
        P(X > rounded_promise) = norm.sf(rounded_promise, loc=mu, scale=sigma)
    """
    if sigma <= 0.0:
        raise ValueError("Standard deviation must be positive.")
    return float(norm.sf(rounded_promise, loc=mu, scale=sigma))


def calculate_actual_late_rate(validation_times, rounded_promise: float) -> dict:
    """
    Calculate the empirical late rate on independent validation records.
    A delivery is late when delivery_time > rounded_promise (<= is on time).
    """
    values = np.asarray(validation_times, dtype=float)
    values = values[np.isfinite(values)]
    total = int(values.size)

    if total == 0:
        raise ValueError("Validation set is empty; cannot compute actual late rate.")

    late_mask = values > rounded_promise
    late_count = int(np.sum(late_mask))
    on_time_count = int(total - late_count)
    actual_late = float(np.mean(late_mask))

    return {
        "total_validation": total,
        "late_count": late_count,
        "on_time_count": on_time_count,
        "actual_late": actual_late,
        "actual_late_pct": float(actual_late * 100.0),
        "actual_on_time_pct": float((1.0 - actual_late) * 100.0),
    }


def calculate_normal_qq_data(training_times) -> dict:
    """
    Compute Normal Q-Q plot coordinates and reference line for training times.
    """
    values = np.asarray(training_times, dtype=float)
    values = values[np.isfinite(values)]
    (theoretical_quantiles, ordered_values), (slope, intercept, _) = probplot(values, dist="norm")
    reference_line = slope * theoretical_quantiles + intercept
    return {
        "theoretical_quantiles": np.asarray(theoretical_quantiles, dtype=float),
        "ordered_values": np.asarray(ordered_values, dtype=float),
        "reference_line": np.asarray(reference_line, dtype=float),
    }
