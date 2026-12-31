# Methodology — Food Delivery 95% Guarantee Calculator

This document explains the business problem, dataset handling, statistical formulas, validation steps, and limitations behind the **Food Delivery 95% Guarantee Calculator**.

---

## 1. Business Problem

Food delivery platforms and restaurants need to quote a delivery time (for example, *"Delivered within 42 minutes"*) before a customer places an order:

- If the quoted time is **too short**, too many orders arrive late and customers lose trust.
- If the quoted time is **too long**, the service looks slow and customers may order elsewhere.

**Goal:** Use historical delivery times to compute a delivery-time promise $T$ such that at least **90%**, **95%**, or **99%** of orders are expected to arrive on time under a **Normal Distribution**, and then check how well that promise performs on separate, unseen delivery records.

---

## 2. Dataset

- **Source:** Public Kaggle [Food Delivery Dataset](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) (`train.csv`).
- **Target column:** `Time_taken(min)` (actual delivery duration in minutes).
- **Optional date column:** `Order_Date` (used only for chronological train/validation splitting when reliably parseable).
- **Expected size:** Approximately 45,593 rows and 20 columns in the original Kaggle file. The app always verifies and displays the actual row and column counts from the loaded CSV rather than hardcoding them.

The remaining columns (weather, rider ratings, vehicle type, traffic, etc.) are intentionally not used so the project stays focused on the core Probability & Statistics method.

---

## 3. Data Cleaning (`data_loader.py`)

Before any calculation runs, `clean_delivery_data()` performs simple, transparent cleaning:

1. **Trim column headers:** Removes leading/trailing spaces from CSV column names.
2. **Check required column:** Verifies that `Time_taken(min)` is present.
3. **Convert to numeric:** Strips an optional leading `(min)` text label (present in the raw Kaggle CSV, e.g., `"(min) 24"`) and converts values strictly to numbers. Invalid or non-numeric entries become missing (`NaN`).
4. **Filter invalid records:** Removes rows with missing, non-finite (`inf`/`-inf`), zero, or negative delivery times.
5. **Preserve real variation:** Genuine slow deliveries are **never** deleted as outliers, and missing values are **never** replaced with averages (imputation would artificially reduce variation and bias the promise).
6. **Audit trail:** Counts of original rows, removed rows by reason, and valid rows kept are reported on the dashboard.

---

## 4. Training / Validation Split (`data_loader.py`)

To test whether the model works on unseen orders, cleaned records are divided into:

- **70% Training set:** Used exclusively to compute the mean ($\mu$) and standard deviation ($\sigma$).
- **30% Validation set:** Held out completely during model fitting and used only to measure the actual late delivery rate.

**How the split is chosen:**
- If `Order_Date` is present, at least 95% of valid rows parse cleanly as dates, and there are at least 3 distinct dates, the data is sorted chronologically so the earlier 70% trains the model and the later 30% validates it.
- Otherwise, a reproducible random 70% / 30% split with fixed seed `42` is used.

---

## 5. Statistical Calculations (`stats_formulas.py`)

### 5.1 Training Mean and Sample Standard Deviation

Using only the $n$ training delivery times $x_1, x_2, \dots, x_n$:

$$\mu = \bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$$

$$\sigma = s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n} (x_i - \bar{x})^2}$$

In Python:
- `mu = np.mean(training_times)`
- `sigma = np.std(training_times, ddof=1)`

### 5.2 Reverse Z-Score Delivery Promise

For a chosen on-time target probability $p \in \{0.90, 0.95, 0.99\}$, we find the **one-sided upper Z-score** $z$ such that $P(Z \le z) = p$:

$$z = \Phi^{-1}(p) = \texttt{scipy.stats.norm.ppf(p)}$$

| Target On-Time Rate ($p$) | Allowed Late Rate ($1 - p$) | One-Sided Reverse Z-Score ($z$) |
| --- | --- | --- |
| 90% | 10% | $\approx 1.2816$ |
| 95% | 5% | $\approx 1.6449$ |
| 99% | 1% | $\approx 2.3263$ |

> **Why $1.6449$ and not $1.96$ for 95%?**
> $1.96$ leaves 2.5% in *each* tail (two-sided 95% interval). Here we only care about deliveries arriving *late* (the upper tail). An order that arrives early is still on time, so the entire 5% late allowance sits in the upper tail, giving $z \approx 1.6449$.

We then solve the Z-score equation $z = \frac{T - \mu}{\sigma}$ in reverse for the exact delivery promise $T$:

$$T = \mu + z \cdot \sigma$$

Finally, we **round $T$ up** to the next whole minute:

$$T_{\text{promise}} = \lceil T \rceil$$

Rounding upward gives customers a clean whole-minute promise and ensures the theoretical late probability does not increase above $1 - p$.

### 5.3 Theoretical vs. Empirical Late Probability

A delivery is defined as **late** strictly when its delivery time is **greater than** the rounded promise ($X > T_{\text{promise}}$). A delivery arriving at or before $T_{\text{promise}}$ is **on time**.

- **Theoretical Normal late probability** (from the fitted Normal curve):

  $$P_{\text{predicted}}(\text{Late}) = P(X > T_{\text{promise}}) = \texttt{scipy.stats.norm.sf(rounded\_promise, loc=mu, scale=sigma)}$$

- **Actual (empirical) validation late probability** (from the held-out 30% validation orders):

  $$P_{\text{actual}}(\text{Late}) = \frac{\text{Number of validation orders with } x_i > T_{\text{promise}}}{\text{Total validation orders}} = \texttt{np.mean(validation\_times > rounded\_promise)}$$

---

## 6. Validating the Normal Distribution Assumption

The calculator never assumes the Normal Distribution fits blindly. It checks suitability in three ways:

1. **Histogram with Fitted Normal PDF Overlay:** Visualizes whether training delivery times form a symmetric bell shape matching the fitted Normal curve.
2. **Normal Q-Q Plot:** Plots ordered training delivery times against theoretical Normal quantiles. Points close to a straight reference line support the Normal assumption; curves or bends at the ends (tails) indicate skewness or non-Normal tail behavior.
3. **Predicted vs. Actual Late Rate Comparison:** Compares the Normal model's predicted late percentage against the real late percentage observed in the separate validation set:
   - If $\text{actual late rate} \le 1 - p$, the target was met in this validation sample.
   - If $\text{actual late rate} > 1 - p$, the app warns that the Normal model underestimated late deliveries in this sample.

---

## 7. Limitations

1. **Non-Normality:** Real food delivery times may be skewed, bounded below by preparation time, or have heavier/lighter tails than a Normal curve.
2. **Market Scope:** One historical dataset does not represent every city, restaurant type, or delivery fleet.
3. **No Future Guarantee:** Passing validation on historical data does not guarantee future performance during storms, traffic spikes, holidays, or staffing shortages.
4. **Statistical Promise vs. Operational Guarantee:** A 95% estimate still expects roughly 5 out of 100 orders to arrive late; it does not mean every single customer receives their order on time.
