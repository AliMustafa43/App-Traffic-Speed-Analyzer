# Food Delivery 95% Guarantee Calculator

A beginner-friendly university Probability & Statistics Streamlit application that uses historical food delivery times to find a realistic delivery-time promise (90%, 95%, or 99% on-time target):

1. Calculates an initial delivery promise using the **Normal Distribution** and **Reverse Z-Score** (42 minutes at the 95% target).
2. Tests that promise on separate later orders to check whether the Normal model was too optimistic.
3. Uses **Empirical Probability** on actual earlier training orders to find the first whole-minute threshold that reaches the target (44 minutes at the 95% target).
4. Tests both promises side-by-side on the same untouched later orders.

**Live App:** https://app-speed-analyzer.streamlit.app/

---

## Project Structure

| File | Purpose |
| --- | --- |
| `app.py` | Single-page Streamlit app with plain-English steps, charts, calculator, empirical adjustment, comparison, and viva guide |
| `data_loader.py` | CSV loading, `Time_taken(min)` cleaning with audit summary, and chronological 70/30 split |
| `stats_formulas.py` | Mean, Standard Deviation, Reverse Z-Score promise, theoretical Normal late rate, empirical training threshold, and validation late rate |
| `METHODOLOGY.md` | Full explanation of formulas, empirical adjustment, validation findings, and limitations |
| `test_calculator.py` | Automated unit, data-leakage, reference-value, and Streamlit UI tests |
| `data/train.csv` | Preloaded Kaggle Food Delivery Dataset (45,593 records); visitors can also remove it and upload their own CSV |
| `.streamlit/config.toml` | Clean light theme configuration |
| `requirements.txt` | Python dependencies (`streamlit`, `pandas`, `numpy`, `scipy`, `plotly`) |

---

## Dataset

Uses the public [Food Delivery Dataset on Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) (`data/train.csv`, target column `Time_taken(min)`).

- **Preloaded at startup:** `data/train.csv` loads automatically when the app opens.
- **Optional removal / custom CSV:** Any visitor can click **Remove dataset** to clear the preloaded file and upload their own CSV (or reload `data/train.csv` anytime).

---

## Local Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Running Tests

```bash
python -m compileall -x "\.venv" .
python test_calculator.py
```
