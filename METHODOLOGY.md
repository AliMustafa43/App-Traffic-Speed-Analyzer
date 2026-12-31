# Methodology — Food Delivery 95% Guarantee Calculator

This document explains the business problem, dataset handling, statistical formulas, empirical adjustment, validation steps, and limitations behind the **Food Delivery 95% Guarantee Calculator**.

---

## 1. The Complete Story in Simple Words

We collect delivery records. We calculate the average (Mean) and variation (Standard Deviation). The **Normal Distribution** gives us an initial delivery-time promise using the **Reverse Z-Score**. We test that promise against separate later orders. When the Normal model turns out to be too optimistic for slower deliveries, we count actual earlier training orders (**Empirical Probability**) to find the smallest whole-minute threshold that meets our target, and then test that better threshold on the same untouched later orders.

---

## 2. Dataset & Cleaning (`data_loader.py`)

- **Source:** Public Kaggle [Food Delivery Dataset](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) (`data/train.csv`, 45,593 rows and 20 columns).
- **Target variable:** `Time_taken(min)` (actual delivery time in minutes).
- **Date column:** `Order_Date` (used only for the chronological 70% / 30% split).

**Cleaning rules (`clean_delivery_data()`):**
1. Trim whitespace from column headers.
2. Verify `Time_taken(min)` exists.
3. Strip an optional leading `(min)` text label (e.g., `"(min) 24"`) and convert strictly to numeric minutes.
4. Remove missing, non-numeric, non-finite, zero, and negative rows.
5. Never replace missing values with averages and never delete genuinely slow deliveries.

---

## 3. Chronological 70% / 30% Split (`data_loader.py`)

- **Earlier 70% (Model / Training data):** Used to calculate the Mean ($\mu$), Standard Deviation ($\sigma$), Normal promise, and empirical whole-minute threshold.
- **Later 30% (Test / Validation data):** Kept completely separate and used **only** to test how well both promises perform on unseen orders.

When `Order_Date` is reliably parseable ($\ge 95\%$ valid dates and $\ge 3$ distinct dates), the app splits chronologically (on `data/train.csv`: 31,915 earlier orders from 2022-02-11 to 2022-03-25 for training, and 13,678 later orders from 2022-03-25 to 2022-04-06 for testing). Otherwise it falls back to a reproducible random 70% / 30% split with `seed = 42`.

---

## 4. Method A — Normal Distribution & Reverse Z-Score (`stats_formulas.py`)

Using only the $n$ training delivery times $x_1, x_2, \dots, x_n$:

$$\mu = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n} (x_i - \bar{x})^2}$$

For a selected on-time target probability $p \in \{0.90, 0.95, 0.99\}$, we find the one-sided upper **Z-Score** $z = \texttt{norm.ppf}(p)$:

| On-Time Target ($p$) | Allowed Late Rate ($1 - p$) | One-Sided Z-Score ($z$) |
| --- | --- | --- |
| 90% of orders | 10% | $\approx 1.2816$ |
| 95% of orders | 5% | $\approx 1.6449$ |
| 99% of orders | 1% | $\approx 2.3263$ |

We work backwards (reverse Z-score) to find the exact delivery time and round **up** to the next whole minute:

$$T = \mu + z \cdot \sigma, \qquad T_{\text{normal}} = \lceil T \rceil$$

The theoretical Normal probability of a late delivery (strictly greater than $T_{\text{normal}}$) is:

$$P_{\text{predicted}}(\text{Late}) = \texttt{norm.sf}(T_{\text{normal}}, \text{loc}=\mu, \text{scale}=\sigma)$$

---

## 5. Method B — Empirical Whole-Minute Threshold (`stats_formulas.py`)

Real delivery times may have more slow orders than a smooth Normal bell curve expects. To find a data-driven adjustment without assuming normality or touching the test data, `calculate_empirical_threshold(training_times, target_probability)` counts actual **training** orders directly:

1. Start at the smallest whole-minute delivery time in the training data.
2. Count how many training orders arrived on time ($\text{delivery time} \le m$).
3. Compute the empirical on-time share: $\frac{\text{count}(x_i \le m)}{n}$.
4. Increase $m$ by 1 minute until the empirical on-time share reaches at least $p$.

---

## 6. Independent Validation on Later Orders

An order is **on time** when $\text{delivery time} \le \text{promise}$, and **late** strictly when $\text{delivery time} > \text{promise}$.

Both promises are tested on the **same untouched 30% validation orders**:

- **Reference findings on `data/train.csv` at the 95% target:**
  - **Normal Distribution estimate:** $\mu = 26.25\text{ min}$, $\sigma = 9.35\text{ min}$, $z = 1.6449 \implies T = 41.63\text{ min} \to \mathbf{42\text{ minutes}}$ (predicted late: $4.61\%$).
  - **Testing 42 minutes on later orders:** $93.41\%$ on time, $6.59\%$ late ($902 / 13,678$) — missed the 95% target because actual deliveries had more slow orders than the Normal curve expected.
  - **Empirical check on earlier training orders:** 42 min = $93.67\%$, 43 min = $94.95\%$, **44 min = $96.16\%$** (first whole minute reaching 95%).
  - **Testing 44 minutes on later orders:** **$95.79\%$ on time**, $4.21\%$ late ($576 / 13,678$) — **met the 95% target in this validation sample.**

---

## 7. Visual Normality Validation

- **Histogram + Fitted Normal Curve:** Compares actual training delivery times (blue bars) against the smooth Normal bell curve (purple line) with a vertical mean marker.
- **Normal Q-Q Plot:** Plots actual delivery times against expected Normal Z-scores. Dots bending away from the straight red reference line (especially in the tails) show why the Normal curve underestimated slow deliveries.

---

## 8. Limitations

1. Real delivery data may not follow a Normal Distribution.
2. One historical dataset does not represent all food delivery markets.
3. Historical test results do not guarantee future delivery performance.
4. A 95% promise does not mean 100% of orders arrive on time — roughly 5% may still arrive late.
