"""
test_calculator.py — Verification tests for the
Food Delivery 95% Guarantee Calculator.

Run with:
    python test_calculator.py
"""

import math
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

import data_loader
import stats_formulas


def test_csv_loading_and_cleaning():
    """Verify CSV loading, header trimming, Kaggle '(min) XX' parsing, and invalid-row removal."""
    raw = pd.DataFrame(
        {
            "  Time_taken(min)  ": [
                "(min) 24",
                " 30 ",
                "(min) 95",     # genuine slow delivery -> must be kept
                "",            # missing
                None,          # missing
                "abc",         # invalid non-numeric
                "inf",         # non-finite
                "0",           # zero -> must be removed
                "-12",         # negative -> must be removed
                "(min) 18.5",
            ],
            " Order_Date ": [
                "01-03-2022",
                "02-03-2022",
                "03-03-2022",
                "04-03-2022",
                "05-03-2022",
                "06-03-2022",
                "07-03-2022",
                "08-03-2022",
                "09-03-2022",
                "10-03-2022",
            ],
        }
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "sample_test.csv")
        raw.to_csv(csv_path, index=False)
        loaded = data_loader.load_csv_file(csv_path)

    cleaned, audit = data_loader.clean_delivery_data(loaded)

    assert audit["raw_rows"] == 10
    assert audit["valid_rows"] == 4
    assert audit["removed_rows"] == 6
    assert audit["missing_rows"] == 2
    assert audit["invalid_numeric_rows"] == 2
    assert audit["zero_or_negative_rows"] == 2
    assert list(cleaned["delivery_time_min"]) == [24.0, 30.0, 95.0, 18.5]

    try:
        data_loader.clean_delivery_data(pd.DataFrame({"wrong_col": [10, 20, 30]}))
        raise AssertionError("Expected ValueError when Time_taken(min) is missing")
    except ValueError as exc:
        assert "Time_taken(min)" in str(exc)

    print("  [PASS] CSV loading and cleaning")


def test_chronological_and_random_splits():
    """Verify chronological split with Order_Date and reproducible random fallback (seed=42)."""
    dates = [f"{day:02d}-03-2022" for day in [10, 1, 9, 2, 8, 3, 7, 4, 6, 5]]
    times = [100, 10, 90, 20, 80, 30, 70, 40, 60, 50]
    df_dated = pd.DataFrame({"Time_taken(min)": times, "Order_Date": dates})

    cleaned_dated, _ = data_loader.clean_delivery_data(df_dated)
    split_chrono = data_loader.split_train_validation(cleaned_dated, train_ratio=0.70, seed=42)

    assert split_chrono["is_chronological"] is True
    assert split_chrono["train_count"] == 7
    assert split_chrono["validation_count"] == 3
    assert list(split_chrono["training_times"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    assert list(split_chrono["validation_times"]) == [80.0, 90.0, 100.0]

    df_nodate = pd.DataFrame({"Time_taken(min)": [15, 20, 25, 30, 35, 40, 45, 50, 55, 60]})
    cleaned_nodate, _ = data_loader.clean_delivery_data(df_nodate)
    split_a = data_loader.split_train_validation(cleaned_nodate, train_ratio=0.70, seed=42)
    split_b = data_loader.split_train_validation(cleaned_nodate, train_ratio=0.70, seed=42)

    assert split_a["is_chronological"] is False
    assert split_a["train_count"] == 7 and split_a["validation_count"] == 3
    assert np.array_equal(split_a["training_times"], split_b["training_times"])
    assert np.array_equal(split_a["validation_times"], split_b["validation_times"])

    print("  [PASS] Chronological and reproducible random splits")


def test_normal_and_empirical_calculations():
    """Verify Normal Z-scores, rounding, empirical threshold, and zero validation leakage."""
    training = np.array([20.0, 25.0, 30.0, 35.0, 40.0])
    params = stats_formulas.calculate_normal_parameters(training)
    assert math.isclose(params["mu"], 30.0, rel_tol=1e-9)
    assert math.isclose(params["sigma"], float(np.std(training, ddof=1)), rel_tol=1e-9)

    expected_z = {0.90: 1.28155, 0.95: 1.64485, 0.99: 2.32635}
    for target_p, ref_z in expected_z.items():
        res = stats_formulas.calculate_delivery_promise(params["mu"], params["sigma"], target_p)
        assert abs(res["z_score"] - ref_z) < 1e-4

        unrounded_cdf = float(norm.cdf(res["exact_promise"], loc=params["mu"], scale=params["sigma"]))
        assert math.isclose(unrounded_cdf, target_p, abs_tol=1e-9)

        assert res["rounded_promise"] >= res["exact_promise"]
        pred_late = stats_formulas.calculate_predicted_late_rate(
            res["rounded_promise"], params["mu"], params["sigma"]
        )
        assert pred_late <= (1.0 - target_p) + 1e-12

    # Explicitly confirm 95% is ~1.64485, not 1.96
    res_95 = stats_formulas.calculate_delivery_promise(params["mu"], params["sigma"], 0.95)
    assert abs(res_95["z_score"] - 1.64485) < 1e-4
    assert abs(res_95["z_score"] - 1.96) > 0.3

    # Known empirical threshold check: 20 values, 18 values <= 30, 19th is 32, 20th is 45
    # 90% = 18/20 -> 30 min; 95% = 19/20 -> 32 min; 99% = 20/20 -> 45 min
    emp_train = np.array([10.0] * 18 + [32.0, 45.0])
    e90 = stats_formulas.calculate_empirical_threshold(emp_train, 0.90)
    e95 = stats_formulas.calculate_empirical_threshold(emp_train, 0.95)
    e99 = stats_formulas.calculate_empirical_threshold(emp_train, 0.99)
    assert e90["smallest_whole_minute"] == 10 and math.isclose(e90["training_on_time_percentage"], 90.0)
    assert e95["smallest_whole_minute"] == 32 and math.isclose(e95["training_on_time_percentage"], 95.0)
    assert e99["smallest_whole_minute"] == 45 and math.isclose(e99["training_on_time_percentage"], 100.0)

    # Manual empirical validation count: strictly > promise is late, <= is on time
    validation = np.array([25.0, 35.0, 40.0, 40.0, 41.0, 55.0])
    actual = stats_formulas.calculate_actual_late_rate(validation, rounded_promise=40)
    assert actual["total_validation"] == 6
    assert actual["late_count"] == 2
    assert actual["on_time_count"] == 4
    assert math.isclose(actual["actual_late"], 2.0 / 6.0, rel_tol=1e-9)

    # Verify zero data leakage: changing validation values must not alter training thresholds
    df_base = pd.DataFrame(
        {
            "Order_Date": [f"{d:02d}-03-2022" for d in range(1, 21)],
            "Time_taken(min)": [20] * 14 + [25, 26, 27, 28, 29, 30],
        }
    )
    df_extreme_val = df_base.copy()
    df_extreme_val.loc[14:, "Time_taken(min)"] = 999  # extreme later validation orders

    c1, _ = data_loader.clean_delivery_data(df_base)
    c2, _ = data_loader.clean_delivery_data(df_extreme_val)
    s1 = data_loader.split_train_validation(c1, train_ratio=0.70)
    s2 = data_loader.split_train_validation(c2, train_ratio=0.70)
    assert np.array_equal(s1["training_times"], s2["training_times"])
    assert stats_formulas.calculate_empirical_threshold(s1["training_times"], 0.95) == (
        stats_formulas.calculate_empirical_threshold(s2["training_times"], 0.95)
    )

    print("  [PASS] Normal, empirical threshold, rounding, and no-leakage checks")


def test_bundled_kaggle_dataset_reference_values():
    """Verify exact 42 vs. 44 minute findings dynamically on data/train.csv when present."""
    if not data_loader.default_dataset_exists():
        print("  [SKIP] data/train.csv not present; skipping Kaggle reference check")
        return

    raw_df = data_loader.load_csv_file(data_loader.DEFAULT_DATA_PATH)
    cleaned_df, audit = data_loader.clean_delivery_data(raw_df)
    split = data_loader.split_train_validation(cleaned_df, train_ratio=0.70, seed=42)

    assert audit["raw_rows"] == 45593
    assert audit["valid_rows"] == 45593
    assert split["is_chronological"] is True
    assert split["train_count"] == 31915
    assert split["validation_count"] == 13678

    tr = split["training_times"]
    va = split["validation_times"]
    params = stats_formulas.calculate_normal_parameters(tr)

    # 95% Normal model checks
    p95 = stats_formulas.calculate_delivery_promise(params["mu"], params["sigma"], 0.95)
    assert abs(p95["exact_promise"] - 41.63) < 0.02
    assert p95["rounded_promise"] == 42

    pred_late_95 = stats_formulas.calculate_predicted_late_rate(42, params["mu"], params["sigma"]) * 100.0
    assert abs(pred_late_95 - 4.61) < 0.02

    val_42 = stats_formulas.calculate_actual_late_rate(va, 42)
    assert abs(val_42["actual_on_time_pct"] - 93.41) < 0.02
    assert abs(val_42["actual_late_pct"] - 6.59) < 0.02
    assert val_42["late_count"] == 902
    assert val_42["total_validation"] == 13678

    # 42, 43, and 44 minute training percentages
    checks = {row["minute"]: row["on_time_percentage"] for row in stats_formulas.calculate_training_minute_checks(tr, [42, 43, 44])}
    assert abs(checks[42] - 93.67) < 0.02
    assert abs(checks[43] - 94.95) < 0.02
    assert abs(checks[44] - 96.16) < 0.02

    emp_95 = stats_formulas.calculate_empirical_threshold(tr, 0.95)
    assert emp_95["smallest_whole_minute"] == 44
    assert abs(emp_95["training_on_time_percentage"] - 96.16) < 0.02

    # Independent validation of 44 minutes
    val_44 = stats_formulas.calculate_actual_late_rate(va, 44)
    assert abs(val_44["actual_on_time_pct"] - 95.79) < 0.02
    assert abs(val_44["actual_late_pct"] - 4.21) < 0.02
    assert val_44["late_count"] == 576
    assert val_44["total_validation"] == 13678

    # 90% and 99% dynamic checks
    for target_p in (0.90, 0.99):
        p_norm = stats_formulas.calculate_delivery_promise(params["mu"], params["sigma"], target_p)
        emp = stats_formulas.calculate_empirical_threshold(tr, target_p)
        assert emp["training_on_time_percentage"] >= target_p * 100.0 - 1e-9
        val_emp = stats_formulas.calculate_actual_late_rate(va, emp["smallest_whole_minute"])
        assert val_emp["total_validation"] == 13678
        assert p_norm["rounded_promise"] >= 1

    print("  [PASS] Bundled Kaggle dataset 42 vs. 44 minute reference checks")


def test_streamlit_interface():
    """Verify app.py across all 3 targets, remove/reload controls, and invalid CSV handling."""
    from streamlit.testing.v1 import AppTest

    app_path = os.path.abspath("app.py")
    default_csv = os.path.abspath(data_loader.DEFAULT_DATA_PATH)
    original_exists = os.path.exists(default_csv)

    # 1. Test against live preloaded data/train.csv if present, or temporary test CSV
    backup_path = None
    if original_exists:
        # First verify live app renders cleanly with real data/train.csv across all 3 targets
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            at = AppTest.from_file(app_path, default_timeout=30)
            at.run()
            assert not at.exception, f"Live CSV run raised exception: {at.exception}"
            assert len(at.title) == 1 and "Food Delivery 95% Guarantee Calculator" in at.title[0].value

            for option in ["90% of orders", "95% of orders", "99% of orders"]:
                at.radio[0].set_value(option).run()
                assert not at.exception, f"Target {option} raised exception: {at.exception}"

            # Test Remove dataset -> Upload screen -> Reload default dataset
            at.button(key="remove_default_btn").click().run()
            assert not at.exception
            assert any("Upload a CSV file above" in info.value for info in at.info)

            at.button(key="reload_default_btn").click().run()
            assert not at.exception
            assert len(at.radio) == 1

            st_warnings = [
                f"{w.category.__name__}: {w.message}"
                for w in caught
                if "streamlit" in str(w.filename).lower() or "app.py" in str(w.filename).lower()
            ]
            assert not st_warnings, f"Unexpected Streamlit warnings: {st_warnings}"

        print("  [PASS] Streamlit UI renders cleanly with real data/train.csv across 90%, 95%, 99%")
        backup_path = default_csv + ".bak_test"
        os.replace(default_csv, backup_path)

    try:
        os.makedirs(os.path.dirname(default_csv), exist_ok=True)

        # 2. Missing data/train.csv state
        at_missing = AppTest.from_file(app_path, default_timeout=30)
        at_missing.run()
        assert not at_missing.exception
        assert any("Upload a CSV file above" in info.value for info in at_missing.info)
        print("  [PASS] Streamlit UI handles missing data/train.csv cleanly")

        # 3. Invalid CSV (missing Time_taken(min) column)
        pd.DataFrame({"other_col": [10, 20, 30]}).to_csv(default_csv, index=False)
        at_bad = AppTest.from_file(app_path, default_timeout=30)
        at_bad.run()
        assert not at_bad.exception
        assert any("Time_taken(min)" in err.value for err in at_bad.error)
        print("  [PASS] Streamlit UI handles invalid CSV gracefully")
    finally:
        if os.path.exists(default_csv):
            os.remove(default_csv)
        if backup_path and os.path.exists(backup_path):
            os.replace(backup_path, default_csv)


if __name__ == "__main__":
    print("Running Food Delivery 95% Guarantee Calculator tests...")
    test_csv_loading_and_cleaning()
    test_chronological_and_random_splits()
    test_normal_and_empirical_calculations()
    test_bundled_kaggle_dataset_reference_values()
    test_streamlit_interface()
    print("\nALL TESTS PASSED!")
