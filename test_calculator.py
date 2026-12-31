"""
test_calculator.py — Simple verification tests for the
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

    # Missing target column should raise a clear ValueError
    try:
        data_loader.clean_delivery_data(pd.DataFrame({"wrong_col": [10, 20, 30]}))
        raise AssertionError("Expected ValueError when Time_taken(min) is missing")
    except ValueError as exc:
        assert "Time_taken(min)" in str(exc)

    print("  [PASS] CSV loading and cleaning")


def test_chronological_and_random_splits():
    """Verify chronological split with Order_Date and reproducible random fallback (seed=42)."""
    # Chronological split: 10 rows across 10 distinct dates (out of order in CSV)
    dates = [f"{day:02d}-03-2022" for day in [10, 1, 9, 2, 8, 3, 7, 4, 6, 5]]
    times = [100, 10, 90, 20, 80, 30, 70, 40, 60, 50]
    df_dated = pd.DataFrame({"Time_taken(min)": times, "Order_Date": dates})

    cleaned_dated, _ = data_loader.clean_delivery_data(df_dated)
    split_chrono = data_loader.split_train_validation(cleaned_dated, train_ratio=0.70, seed=42)

    assert split_chrono["is_chronological"] is True
    assert split_chrono["train_count"] == 7
    assert split_chrono["validation_count"] == 3
    # Earliest 7 dates correspond to 10..70; latest 3 correspond to 80..100
    assert list(split_chrono["training_times"]) == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    assert list(split_chrono["validation_times"]) == [80.0, 90.0, 100.0]

    # Random fallback when Order_Date is absent -> must be reproducible with seed=42
    df_nodate = pd.DataFrame({"Time_taken(min)": [15, 20, 25, 30, 35, 40, 45, 50, 55, 60]})
    cleaned_nodate, _ = data_loader.clean_delivery_data(df_nodate)
    split_a = data_loader.split_train_validation(cleaned_nodate, train_ratio=0.70, seed=42)
    split_b = data_loader.split_train_validation(cleaned_nodate, train_ratio=0.70, seed=42)

    assert split_a["is_chronological"] is False
    assert split_a["train_count"] == 7 and split_a["validation_count"] == 3
    assert np.array_equal(split_a["training_times"], split_b["training_times"])
    assert np.array_equal(split_a["validation_times"], split_b["validation_times"])

    print("  [PASS] Chronological and reproducible random splits")


def test_normal_and_reverse_z_calculations():
    """Verify Z-scores, unrounded 95% probability, upward rounding, and manual late counts."""
    # Known training data (simple exact numbers)
    training = np.array([20.0, 25.0, 30.0, 35.0, 40.0])
    params = stats_formulas.calculate_normal_parameters(training)
    assert math.isclose(params["mu"], 30.0, rel_tol=1e-9)
    assert math.isclose(params["sigma"], float(np.std(training, ddof=1)), rel_tol=1e-9)

    expected_z = {
        0.90: 1.28155,
        0.95: 1.64485,
        0.99: 2.32635,
    }

    for target_p, ref_z in expected_z.items():
        res = stats_formulas.calculate_delivery_promise(params["mu"], params["sigma"], target_p)
        assert abs(res["z_score"] - ref_z) < 1e-4, f"Unexpected Z for {target_p}: {res['z_score']}"

        # Unrounded threshold should give exact theoretical on-time probability == target_p
        unrounded_cdf = float(norm.cdf(res["exact_promise"], loc=params["mu"], scale=params["sigma"]))
        assert math.isclose(unrounded_cdf, target_p, abs_tol=1e-9)

        # Rounding UP must never increase the theoretical late probability above (1 - target_p)
        assert res["rounded_promise"] >= res["exact_promise"]
        pred_late = stats_formulas.calculate_predicted_late_rate(
            res["rounded_promise"], params["mu"], params["sigma"]
        )
        assert pred_late <= (1.0 - target_p) + 1e-12

    # Explicitly verify 95% uses one-sided ~1.64485, NOT 1.96
    res_95 = stats_formulas.calculate_delivery_promise(params["mu"], params["sigma"], 0.95)
    assert abs(res_95["z_score"] - 1.64485) < 1e-4
    assert abs(res_95["z_score"] - 1.96) > 0.3

    # Manually verify empirical late probability: strictly > promise is late, <= is on time
    # Promise = 40: [25, 35, 40, 40.0, 41, 55] -> 2 late out of 6 = 1/3
    validation = np.array([25.0, 35.0, 40.0, 40.0, 41.0, 55.0])
    actual = stats_formulas.calculate_actual_late_rate(validation, rounded_promise=40)
    assert actual["total_validation"] == 6
    assert actual["late_count"] == 2
    assert actual["on_time_count"] == 4
    assert math.isclose(actual["actual_late"], 2.0 / 6.0, rel_tol=1e-9)

    print("  [PASS] Normal Distribution, reverse Z-score, rounding, and empirical late rate")


def test_streamlit_interface():
    """Verify app.py handles missing CSV, valid CSV across all targets, and invalid CSV gracefully."""
    from streamlit.testing.v1 import AppTest

    app_path = os.path.abspath("app.py")
    default_csv = os.path.abspath(data_loader.DEFAULT_DATA_PATH)
    original_exists = os.path.exists(default_csv)

    # 1. Missing file state (only run directly if data/train.csv does not already exist)
    if not original_exists:
        at_missing = AppTest.from_file(app_path, default_timeout=30)
        at_missing.run()
        assert not at_missing.exception, f"Missing-file state raised exception: {at_missing.exception}"
        assert any("Upload" in info.value for info in at_missing.info)
        print("  [PASS] Streamlit UI handles missing data/train.csv cleanly")

    # 2. Valid dataset via temporary data/train.csv (restore clean state afterwards)
    backup_path = None
    if original_exists:
        backup_path = default_csv + ".bak_test"
        os.replace(default_csv, backup_path)

    try:
        os.makedirs(os.path.dirname(default_csv), exist_ok=True)
        # Small known synthetic test file (strictly for automated testing; removed after test)
        rng = np.random.default_rng(123)
        n_rows = 200
        test_df = pd.DataFrame(
            {
                "Order_Date": [f"{(i % 20) + 1:02d}-03-2022" for i in range(n_rows)],
                "Time_taken(min)": [f"(min) {max(5, int(round(v)))}" for v in rng.normal(28.0, 7.0, size=n_rows)],
            }
        )
        test_df.to_csv(default_csv, index=False)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            at = AppTest.from_file(app_path, default_timeout=30)
            at.run()
            assert not at.exception, f"Valid CSV run raised exception: {at.exception}"
            assert len(at.title) == 1 and "Food Delivery 95% Guarantee Calculator" in at.title[0].value

            # Switch across all three target selections: 90%, 95%, 99%
            for option in [
                "90% on-time (max 10% late)",
                "95% on-time (max 5% late)",
                "99% on-time (max 1% late)",
            ]:
                at.radio[0].set_value(option).run()
                assert not at.exception, f"Target {option} raised exception: {at.exception}"

            # User clicks "Remove dataset" -> clears default CSV and shows upload screen
            at.button(key="remove_default_btn").click().run()
            assert not at.exception, f"Remove dataset button raised exception: {at.exception}"
            assert any("Upload a CSV file above" in info.value for info in at.info)

            # User clicks "Reload default data/train.csv" -> restores preloaded dataset
            at.button(key="reload_default_btn").click().run()
            assert not at.exception, f"Reload default button raised exception: {at.exception}"
            assert len(at.radio) == 1

            st_warnings = [
                f"{w.category.__name__}: {w.message}"
                for w in caught
                if "streamlit" in str(w.filename).lower() or "app.py" in str(w.filename).lower()
            ]
            if st_warnings:
                print("  [WARN] Streamlit warnings detected:", st_warnings[:3])

        print("  [PASS] Streamlit UI renders cleanly across 90%, 95%, and 99% targets")

        # 3. Invalid CSV (missing Time_taken(min) column)
        pd.DataFrame({"other_col": [10, 20, 30]}).to_csv(default_csv, index=False)
        at_bad = AppTest.from_file(app_path, default_timeout=30)
        at_bad.run()
        assert not at_bad.exception, f"Invalid CSV raised uncaught exception: {at_bad.exception}"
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
    test_normal_and_reverse_z_calculations()
    test_streamlit_interface()
    print("\nALL TESTS PASSED!")
