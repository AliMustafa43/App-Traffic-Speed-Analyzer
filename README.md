# Food Delivery 95% Guarantee Calculator

A beginner-friendly university Probability & Statistics Streamlit application that calculates a data-driven food delivery promise (90%, 95%, or 99% on-time target) using the **Normal Distribution** and **reverse Z-score**, then validates that promise against separate actual delivery records.

**Live App:** https://app-speed-analyzer.streamlit.app/

---

## Project Structure

| File | Purpose |
| --- | --- |
| `app.py` | Single-page Streamlit interface, charts, calculator, validation results, and viva guide |
| `data_loader.py` | CSV loading, `Time_taken(min)` cleaning with audit counts, and 70/30 train/validation split |
| `stats_formulas.py` | Mean, sample standard deviation, reverse Z-score promise, theoretical & actual late rates, Q-Q data |
| `METHODOLOGY.md` | Detailed explanation of formulas, statistical assumptions, validation, and limitations |
| `test_calculator.py` | Automated unit and Streamlit UI verification tests |
| `data/` | Folder where you place the Kaggle `train.csv` file (`data/train.csv` is ignored by Git) |
| `.streamlit/config.toml` | Light UI theme configuration |
| `requirements.txt` | Python package dependencies (`streamlit`, `pandas`, `numpy`, `scipy`, `plotly`) |

---

## Dataset Setup (Kaggle `train.csv`)

This project uses the public [Food Delivery Dataset on Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) (`train.csv`, target column `Time_taken(min)`).

1. Download the dataset from Kaggle and extract `train.csv`.
2. Choose either option:
   - **Automatic local loading:** Save the file at `data/train.csv` in this project folder.
   - **Direct upload:** Run the app without `data/train.csv` and upload `train.csv` directly in the browser.

> `data/train.csv` is excluded in `.gitignore` so the raw Kaggle CSV is not accidentally committed to a public GitHub repository.

---

## Local Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Running Tests

```bash
python -m compileall .
python test_calculator.py
```
