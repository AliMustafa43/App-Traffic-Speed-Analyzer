"""
stats_formulas.py — Normal Distribution, Reverse Z-Score, and Empirical Threshold calculations.

Simple, beginner-friendly probability and statistics functions for the
Food Delivery 95% Guarantee Calculator:
- Training mean (mu) and sample standard deviation (sigma)
- Reverse Z-score delivery promise: T = mu + z * sigma (rounded up)
- Theoretical Normal late probability: P(X > rounded_promise)
- Empirical training threshold: smallest whole minute reaching the target on training orders
- Empirical validation late probability: share of actual test orders > promise
- Normal Q-Q plot coordinates for visually checking whether the Normal curve matches the data
"""

import math
import numpy as np
from scipy.stats import norm, probplot


def calculate_normal_parameters(training_times) -> dict:
    """
    Calculate the mean (average delivery time) and sample standard deviation
    (ddof=1, how spread out delivery times are) using training orders only.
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
    Use the reverse Z-score formula to find the Normal Distribution delivery promise:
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


def calculate_empirical_threshold(training_times, target_probability: float) -> dict:
    """
    Find the smallest whole-minute delivery time at which at least
    `target_probability` of actual TRAINING orders arrived on time.

    An order is on time when its delivery time <= threshold.
    We step upward one whole minute at a time starting from the smallest
    whole-minute threshold in the training data, without refitting the Normal curve.
    """
    if not (0.0 < target_probability < 1.0):
        raise ValueError("Target probability must be strictly between 0 and 1.")

    values = np.asarray(training_times, dtype=float)
    values = values[np.isfinite(values)]
    training_total = int(values.size)

    if training_total == 0:
        raise ValueError("Training set is empty; cannot compute empirical threshold.")

    start_minute = int(math.floor(float(np.min(values))))
    max_minute = int(math.ceil(float(np.max(values))))

    # Step up 1 minute at a time until the training on-time share reaches the target
    chosen_minute = max_minute
    chosen_on_time_count = training_total
    for minute in range(start_minute, max_minute + 1):
        on_time_count = int(np.sum(values <= minute))
        on_time_fraction = on_time_count / training_total
        if on_time_fraction >= target_probability - 1e-12:
            chosen_minute = minute
            chosen_on_time_count = on_time_count
            break

    training_on_time_percentage = float((chosen_on_time_count / training_total) * 100.0)

    return {
        "smallest_whole_minute": int(chosen_minute),
        "training_on_time_count": int(chosen_on_time_count),
        "training_total": int(training_total),
        "training_on_time_percentage": training_on_time_percentage,
    }


def calculate_training_minute_checks(training_times, minutes: list[int]) -> list[dict]:
    """
    Compute the exact empirical on-time count and percentage on training data
    for a short list of whole-minute candidate thresholds (for display).
    """
    values = np.asarray(training_times, dtype=float)
    values = values[np.isfinite(values)]
    total = int(values.size)
    if total == 0:
        return []

    rows = []
    for minute in sorted(set(int(m) for m in minutes)):
        on_time_count = int(np.sum(values <= minute))
        rows.append(
            {
                "minute": minute,
                "on_time_count": on_time_count,
                "total": total,
                "on_time_percentage": float((on_time_count / total) * 100.0),
            }
        )
    return rows


def calculate_actual_late_rate(validation_times, rounded_promise: float) -> dict:
    """
    Calculate the empirical late and on-time rates on independent validation records.
    A delivery is late ONLY when delivery_time > promise (<= promise is on time).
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
