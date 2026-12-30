"""
report_extra_checks.py — Standalone verification script for report figures
not shown directly on the Streamlit dashboard (MA301).
"""

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, poisson, skew, spearmanr

from data_loader import clean_events, make_windows
from stats_formulas import simple_linear_regression


def main() -> None:
    # Load and prepare data using the exact same pipeline as app.py
    raw_df = pd.read_csv("sample_data.csv")
    events, _ = clean_events(raw_df, "timestamp", "response_time_ms", "ms (×1)")
    all_win, reg_win = make_windows(events, "1 hour", 5, 1000.0, 95.0)

    delays = events["delay_ms"].to_numpy(dtype=float)
    counts = all_win["request_count"].to_numpy(dtype=int)

    # ------------------------------------------------------------------
    # Section 2.2: Descriptive extras
    # ------------------------------------------------------------------
    n = int(delays.size)
    mean_d = float(np.mean(delays))
    median_d = float(np.median(delays))
    std_d = float(np.std(delays, ddof=1))
    q1 = float(np.percentile(delays, 25))
    q3 = float(np.percentile(delays, 75))
    p90 = float(np.percentile(delays, 90))
    p95 = float(np.percentile(delays, 95))
    min_d = float(np.min(delays))
    max_d = float(np.max(delays))
    skew_d = float(skew(delays))
    cv_pct = float(std_d / mean_d * 100.0)

    print("=" * 68)
    print("Section 2.2 — Descriptive Extras (Response Time in ms)")
    print("=" * 68)
    print(f"N          : {n:,}")
    print(f"Mean       : {mean_d:,.2f} ms")
    print(f"Median     : {median_d:,.2f} ms")
    print(f"Sample Std : {std_d:,.2f} ms (ddof=1)")
    print(f"Q1 (p25)   : {q1:,.2f} ms")
    print(f"Q3 (p75)   : {q3:,.2f} ms")
    print(f"p90        : {p90:,.2f} ms")
    print(f"p95        : {p95:,.2f} ms")
    print(f"Min        : {min_d:,.2f} ms")
    print(f"Max        : {max_d:,.2f} ms")
    print(f"Skewness   : {skew_d:.2f}")
    print(f"CV         : {cv_pct:.1f}%")

    # ------------------------------------------------------------------
    # Section 3.1: Hourly arrivals (Poisson vs Negative Binomial)
    # ------------------------------------------------------------------
    w = int(counts.size)
    c_mean = float(np.mean(counts))
    c_var = float(np.var(counts, ddof=1))
    vmr = float(c_var / c_mean)
    r_nb = float((c_mean ** 2) / (c_var - c_mean))
    p_nb = float(r_nb / (r_nb + c_mean))

    bins = [
        ("0–8", 0, 8),
        ("9–26", 9, 26),
        ("27–35", 27, 35),
        ("36–62", 36, 62),
        ("63 or more", 63, None),
    ]

    print("\n" + "=" * 68)
    print("Section 3.1 — Hourly Arrivals (Poisson vs Negative Binomial)")
    print("=" * 68)
    print(f"Windows (W)          : {w}")
    print(f"Sample Mean (lambda) : {c_mean:.4f}")
    print(f"Sample Variance      : {c_var:.4f} (ddof=1)")
    print(f"VMR (Var / Mean)     : {vmr:.4f}")
    print(f"NegBin MoM r         : {r_nb:.3f}")
    print(f"NegBin MoM p         : {p_nb:.3f}")
    print()
    print(f"{'Bin':<14} {'Observed':>10} {'Poisson Exp.':>14} {'NegBin Exp.':>14}")
    print("-" * 56)

    obs_total = 0
    pois_total = 0.0
    nb_total = 0.0
    for label, lo, hi in bins:
        if hi is None:
            obs = int(np.sum(counts >= lo))
            p_pois = float(1.0 - poisson.cdf(lo - 1, c_mean))
            p_negbin = float(1.0 - nbinom.cdf(lo - 1, r_nb, p_nb))
        else:
            obs = int(np.sum((counts >= lo) & (counts <= hi)))
            lower_pois = 0.0 if lo == 0 else float(poisson.cdf(lo - 1, c_mean))
            lower_nb = 0.0 if lo == 0 else float(nbinom.cdf(lo - 1, r_nb, p_nb))
            p_pois = float(poisson.cdf(hi, c_mean) - lower_pois)
            p_negbin = float(nbinom.cdf(hi, r_nb, p_nb) - lower_nb)

        exp_pois = w * p_pois
        exp_nb = w * p_negbin
        obs_total += obs
        pois_total += exp_pois
        nb_total += exp_nb
        print(f"{label:<14} {obs:>10d} {exp_pois:>14.2f} {exp_nb:>14.2f}")

    print("-" * 56)
    print(f"{'Total':<14} {obs_total:>10d} {pois_total:>14.2f} {nb_total:>14.2f}")

    # ------------------------------------------------------------------
    # Section 3.2: Response-time models — P(delay > 1,000 ms)
    # ------------------------------------------------------------------
    threshold_ms = 1000.0
    p_obs = float(np.mean(delays > threshold_ms))
    p_norm = float(1.0 - norm.cdf(threshold_ms, loc=mean_d, scale=std_d))

    log_delays = np.log(delays)
    log_mean = float(np.mean(log_delays))
    log_std = float(np.std(log_delays, ddof=1))
    p_lognorm = float(1.0 - norm.cdf(np.log(threshold_ms), loc=log_mean, scale=log_std))

    print("\n" + "=" * 68)
    print("Section 3.2 — Response-Time Models: P(delay > 1,000 ms)")
    print("=" * 68)
    print(f"Observed data : {p_obs:.4f} ({p_obs * 100:.2f}%)")
    print(f"Normal model  : {p_norm:.4f} ({p_norm * 100:.2f}%)  [mean={mean_d:.2f}, std={std_d:.2f}]")
    print(f"Lognormal     : {p_lognorm:.4f} ({p_lognorm * 100:.2f}%)  [log_mean={log_mean:.4f}, log_std={log_std:.4f}]")

    # ------------------------------------------------------------------
    # Section 4.2: Regression extras
    # ------------------------------------------------------------------
    x_reg = reg_win["request_count"].to_numpy(dtype=float)
    y_p95 = reg_win["target_pct_delay_ms"].to_numpy(dtype=float)
    y_mean = reg_win["mean_delay_ms"].to_numpy(dtype=float)

    sp_res = spearmanr(x_reg, y_p95)
    reg_p95 = simple_linear_regression(x_reg, y_p95, threshold_ms)
    reg_mean = simple_linear_regression(x_reg, y_mean, threshold_ms)

    print("\n" + "=" * 68)
    print("Section 4.2 — Regression Extras (Hours with >= 5 requests)")
    print("=" * 68)
    print(f"Regression windows (m)                 : {len(reg_win)}")
    print(f"Spearman rho (count vs window p95)     : {sp_res.statistic:.3f} (p = {sp_res.pvalue:.3e})")
    print(f"Linear regression R² (window p95)      : {reg_p95['r_squared']:.3f} (r = {reg_p95['r']:.3f})")
    print(
        f"Linear regression R² (window mean)     : {reg_mean['r_squared']:.3f} "
        f"(r = {reg_mean['r']:.3f}, b0 = {reg_mean['b0']:.2f}, b1 = {reg_mean['b1']:.2f})"
    )

    # ------------------------------------------------------------------
    # Section 4.3: Individual-hours SLA check
    # ------------------------------------------------------------------
    low_band = reg_win[(reg_win["request_count"] >= 5) & (reg_win["request_count"] <= 50)]
    high_band = reg_win[reg_win["request_count"] >= 51]

    print("\n" + "=" * 68)
    print("Section 4.3 — Individual-Hours SLA Check (Target: 95% <= 1,000 ms)")
    print("=" * 68)
    for label, sub in [("5 to 50 req/hr", low_band), ("51 or more req/hr", high_band)]:
        total_hrs = int(len(sub))
        missed_hrs = int((~sub["sla_passed"]).sum())
        missed_pct = (missed_hrs / total_hrs * 100.0) if total_hrs > 0 else 0.0
        print(f"{label:<20}: {missed_hrs:>2d} / {total_hrs:<2d} hours missed SLA ({missed_pct:.1f}%)")


if __name__ == "__main__":
    main()
