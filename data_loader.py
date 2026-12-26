"""data_loader.py — Simple, transparent CSV loading, cleaning, windowing, and sample generation (MA301)."""

import os
import numpy as np
import pandas as pd

RANDOM_SEED = 42
UNIT_TO_MS = {"ms (×1)": 1.0, "seconds (×1,000)": 1000.0, "minutes (×60,000)": 60000.0}
WINDOW_FREQ = {"5 min": "5min", "15 min": "15min", "1 hour": "1h"}


def create_sample_csv(path: str = "sample_data.csv", seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate 7 days (168 hourly windows, 5,038 actual rows at seed=42) of simulated server logs."""
    rng = np.random.default_rng(seed)
    start_time = pd.Timestamp("2026-03-02 00:00:00")
    hourly_profile = np.array([
        6.0, 3.0, 1.2, 0.4, 0.8, 4.0, 12.0, 22.0, 34.0, 44.0, 52.0, 62.0,
        66.0, 56.0, 46.0, 42.0, 45.0, 52.0, 58.0, 64.0, 54.0, 36.0, 20.0, 11.0,
    ])
    timestamps, delays_ms = [], []

    for h in range(168):
        day_factor = 0.68 if (h // 24) >= 5 else 1.04
        burst_factor = float(rng.gamma(4.5, 1.0 / 4.5))
        count = int(rng.poisson(max(hourly_profile[h % 24] * day_factor * burst_factor, 0.1)))
        if h in (0, 167) and count == 0:
            count = 3
        if count == 0:
            continue

        hour_start = start_time + pd.Timedelta(hours=h)
        offsets = np.sort(rng.uniform(0.0, 3599.0, size=count))
        delays = rng.lognormal(np.log(170.0 + 3.65 * count), 0.41 + 0.0022 * min(count, 95), size=count)
        spikes = rng.random(count) < (0.015 + (0.030 if count >= 52 else 0.0))
        if np.any(spikes):
            delays[spikes] += rng.uniform(680.0, 1550.0, size=int(np.sum(spikes)))

        for sec, d_ms in zip(offsets, delays):
            timestamps.append((hour_start + pd.Timedelta(seconds=float(sec))).strftime("%Y-%m-%d %H:%M:%S"))
            delays_ms.append(round(float(d_ms), 2))

    df = pd.DataFrame({"timestamp": timestamps, "response_time_ms": delays_ms})
    df.to_csv(path, index=False)
    return df


def ensure_sample_csv(path: str = "sample_data.csv", seed: int = RANDOM_SEED) -> str:
    """Create sample_data.csv with fixed seed=42 if missing or empty."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        create_sample_csv(path=path, seed=seed)
    return path


def clean_events(raw_df: pd.DataFrame, time_col: str, delay_col: str, unit_label: str):
    """Clean raw event rows without imputing blanks; convert delays to ms and return (cleaned_df, audit)."""
    raw_rows = int(len(raw_df))
    t_raw, d_raw = raw_df[time_col], raw_df[delay_col]
    blank_mask = t_raw.isna() | (t_raw.astype(str).str.strip() == "") | d_raw.isna() | (d_raw.astype(str).str.strip() == "")

    parsed_ts = pd.to_datetime(t_raw, errors="coerce", utc=True).dt.tz_localize(None)
    bad_ts_mask = (~blank_mask) & parsed_ts.isna()

    num_delay = pd.to_numeric(d_raw, errors="coerce") * UNIT_TO_MS.get(unit_label, 1.0)
    non_num_mask = (~blank_mask) & (~bad_ts_mask) & (~np.isfinite(num_delay))
    neg_mask = (~blank_mask) & (~bad_ts_mask) & (~non_num_mask) & (num_delay < 0.0)
    keep_mask = (~blank_mask) & (~bad_ts_mask) & (~non_num_mask) & (num_delay >= 0.0)

    cleaned = pd.DataFrame({
        "timestamp": parsed_ts[keep_mask],
        "delay_ms": num_delay[keep_mask].astype(float),
    }).sort_values("timestamp").reset_index(drop=True)

    audit = {
        "raw_rows": raw_rows, "valid_rows": int(len(cleaned)), "dropped_rows": int(raw_rows - len(cleaned)),
        "blank_rows": int(blank_mask.sum()), "invalid_timestamp_rows": int(bad_ts_mask.sum()),
        "non_numeric_rows": int(non_num_mask.sum()), "negative_delay_rows": int(neg_mask.sum()),
        "low_row_warning": bool(0 < len(cleaned) < 50),
    }
    return cleaned, audit


def make_windows(events_df: pd.DataFrame, window_size: str, min_req: int, sla_threshold_ms: float, sla_target_pct: float):
    """Build all_windows (W, preserving 0-request windows) and reg_windows (m, count >= min_req)."""
    freq = WINDOW_FREQ.get(window_size, "1h")
    floored = events_df["timestamp"].dt.floor(freq)
    full_idx = pd.date_range(floored.min(), floored.max(), freq=freq)
    if len(full_idx) > 50000:
        full_idx = events_df.groupby(floored)["delay_ms"].count().index

    grp = events_df.groupby(floored)["delay_ms"]
    counts = grp.count().reindex(full_idx, fill_value=0).astype(int)
    means = grp.mean().reindex(full_index := full_idx)
    target_delays = grp.quantile(sla_target_pct / 100.0).reindex(full_index)
    breaches = (events_df["delay_ms"] > sla_threshold_ms).groupby(floored).sum().reindex(full_index, fill_value=0).astype(int)

    c_arr, b_arr = counts.to_numpy(), breaches.to_numpy()
    comp_pct = np.where(c_arr > 0, ((c_arr - b_arr) / np.maximum(c_arr, 1)) * 100.0, 100.0)
    all_windows = pd.DataFrame({
        "window_start": full_index, "request_count": c_arr, "mean_delay_ms": means.to_numpy(dtype=float),
        "target_pct_delay_ms": target_delays.to_numpy(dtype=float), "breach_count": b_arr,
        "compliance_pct": comp_pct, "sla_passed": np.where(c_arr > 0, comp_pct >= sla_target_pct - 1e-9, True),
    })
    reg_windows = all_windows[(all_windows["request_count"] >= int(min_req)) & all_windows["target_pct_delay_ms"].notna()].reset_index(drop=True)
    return all_windows, reg_windows
