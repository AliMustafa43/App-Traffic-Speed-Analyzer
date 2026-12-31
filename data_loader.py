"""
data_loader.py — Load, clean, and split food delivery time records.

Designed for the Food Delivery 95% Guarantee Calculator:
- Loads data/train.csv when present, or a user-uploaded CSV.
- Cleans the target column Time_taken(min) without inventing missing values.
- Splits cleaned records into 70% training data and 30% independent validation data.
"""

import os
import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = os.path.join("data", "train.csv")
TARGET_COLUMN = "Time_taken(min)"
DATE_COLUMN = "Order_Date"
RANDOM_SEED = 42


def default_dataset_exists(path: str = DEFAULT_DATA_PATH) -> bool:
    """Return True if the default Kaggle CSV file exists and is non-empty."""
    return os.path.isfile(path) and os.path.getsize(path) > 0


def load_csv_file(source) -> pd.DataFrame:
    """Read a CSV from a file path or a Streamlit uploaded file object."""
    return pd.read_csv(source)


def _parse_delivery_times(series: pd.Series) -> pd.Series:
    """
    Convert delivery times to numeric minutes.

    The Kaggle Food Delivery Dataset stores values like "(min) 24", while other
    CSVs may store plain numbers like 24 or "24.5". We strip an optional leading
    "(min)" label and convert everything else strictly with pd.to_numeric so
    invalid text becomes NaN.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned_text = (
        series.astype(str)
        .str.strip()
        .str.replace(r"^\(min\)\s*", "", regex=True, case=False)
        .str.strip()
    )
    # Restore genuine missing values before numeric conversion
    cleaned_text = cleaned_text.where(series.notna(), other=np.nan)
    return pd.to_numeric(cleaned_text, errors="coerce")


def _parse_order_dates(series: pd.Series) -> pd.Series:
    """
    Parse Order_Date values into timestamps.

    The Kaggle dataset uses DD-MM-YYYY (for example, "19-03-2022"). We try that
    format first and fall back to pandas' general date parser if needed.
    """
    text = series.astype(str).str.strip()
    text = text.where(series.notna() & (text != "") & (text.str.lower() != "nan"), other=np.nan)

    parsed_dmy = pd.to_datetime(text, format="%d-%m-%Y", errors="coerce")
    if parsed_dmy.notna().mean() >= 0.95:
        return parsed_dmy

    return pd.to_datetime(text, errors="coerce")


def clean_delivery_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean raw delivery records and return (cleaned_df, audit_summary).

    Cleaning rules:
    1. Strip whitespace from column headers.
    2. Require the target column Time_taken(min).
    3. Convert delivery times to numbers; invalid entries become missing (NaN).
    4. Remove missing, non-finite, zero, and negative delivery times.
    5. Never delete genuine slow deliveries and never fill missing values with averages.
    """
    df = raw_df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{TARGET_COLUMN}' was not found. "
            f"Available columns: {', '.join(df.columns)}"
        )

    raw_rows = int(len(df))
    raw_values = df[TARGET_COLUMN]

    # Identify blank / missing entries before numeric conversion
    raw_text = raw_values.astype(str).str.strip()
    missing_mask = raw_values.isna() | (raw_text == "") | (raw_text.str.lower() == "nan")

    # Convert to numeric minutes (invalid text becomes NaN)
    numeric_times = _parse_delivery_times(raw_values)
    non_numeric_or_non_finite_mask = (~missing_mask) & (~np.isfinite(numeric_times))

    # Identify zero or negative delivery times
    zero_or_negative_mask = (~missing_mask) & (~non_numeric_or_non_finite_mask) & (numeric_times <= 0.0)

    # Keep only strictly positive, finite delivery times (genuine slow deliveries stay)
    valid_mask = (~missing_mask) & (~non_numeric_or_non_finite_mask) & (numeric_times > 0.0)

    cleaned_data = {"delivery_time_min": numeric_times[valid_mask].astype(float).to_numpy()}
    if DATE_COLUMN in df.columns:
        cleaned_data["order_date"] = _parse_order_dates(df.loc[valid_mask, DATE_COLUMN]).to_numpy()

    cleaned_df = pd.DataFrame(cleaned_data).reset_index(drop=True)

    valid_rows = int(len(cleaned_df))
    audit = {
        "raw_rows": raw_rows,
        "valid_rows": valid_rows,
        "removed_rows": int(raw_rows - valid_rows),
        "missing_rows": int(missing_mask.sum()),
        "invalid_numeric_rows": int(non_numeric_or_non_finite_mask.sum()),
        "zero_or_negative_rows": int(zero_or_negative_mask.sum()),
        "original_columns": int(len(df.columns)),
    }
    return cleaned_df, audit


def split_train_validation(
    cleaned_df: pd.DataFrame,
    train_ratio: float = 0.70,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Split cleaned delivery times into 70% training and 30% validation sets.

    Uses a chronological split by Order_Date when that column is reliably
    parseable (>= 95% valid dates) and contains at least 3 distinct dates.
    Otherwise uses a reproducible random split with seed=42.
    """
    n_total = int(len(cleaned_df))
    if n_total < 3:
        raise ValueError(
            f"At least 3 valid delivery records are needed to split into training "
            f"and validation sets, but only {n_total} valid record(s) remained."
        )

    train_size = int(round(n_total * train_ratio))
    # Ensure at least 2 training rows (for sample std dev) and 1 validation row
    train_size = max(2, min(n_total - 1, train_size))

    use_chronological = False
    if "order_date" in cleaned_df.columns:
        dates = pd.to_datetime(cleaned_df["order_date"], errors="coerce")
        parse_rate = float(dates.notna().mean())
        distinct_dates = int(dates.nunique(dropna=True))
        if parse_rate >= 0.95 and distinct_dates >= 3:
            use_chronological = True

    if use_chronological:
        ordered = cleaned_df.sort_values(by="order_date", kind="mergesort", na_position="last")
        train_df = ordered.iloc[:train_size]
        val_df = ordered.iloc[train_size:]

        train_dates = pd.to_datetime(train_df["order_date"], errors="coerce").dropna()
        val_dates = pd.to_datetime(val_df["order_date"], errors="coerce").dropna()
        date_range_note = ""
        if not train_dates.empty and not val_dates.empty:
            date_range_note = (
                f" (training: {train_dates.min().strftime('%Y-%m-%d')} to "
                f"{train_dates.max().strftime('%Y-%m-%d')}; "
                f"validation: {val_dates.min().strftime('%Y-%m-%d')} to "
                f"{val_dates.max().strftime('%Y-%m-%d')})"
            )

        split_method = f"Chronological 70% / 30% split using Order_Date{date_range_note}"
        is_chronological = True
    else:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n_total)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]

        train_df = cleaned_df.iloc[train_idx]
        val_df = cleaned_df.iloc[val_idx]
        split_method = f"Reproducible random 70% / 30% split (seed = {seed})"
        is_chronological = False

    return {
        "training_times": train_df["delivery_time_min"].to_numpy(dtype=float),
        "validation_times": val_df["delivery_time_min"].to_numpy(dtype=float),
        "train_count": int(len(train_df)),
        "validation_count": int(len(val_df)),
        "split_method": split_method,
        "is_chronological": is_chronological,
    }
