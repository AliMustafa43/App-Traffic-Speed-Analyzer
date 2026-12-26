# Methodology — App Traffic & Speed Analyzer

This file explains how every number on the dashboard is calculated. The dashboard itself shows only
plain-English results; the formulas, the reasons behind each choice, and the code locations are here.

**Course:** MA301 — Probability & Statistics (Complex Computing Problem)

**Decision question:** At what traffic volume does the app stop reliably meeting its speed goal (SLA),
and should extra capacity be added during peak hours?

---

## 1. How the files work together

```text
sample_data.csv / your CSV
        │
        ▼
data_loader.py     → cleans rows, converts delays to ms, groups requests into time windows
        │
        ▼
stats_formulas.py  → runs the 5 statistical methods with plain NumPy sums and means
        │
        ▼
app.py             → sidebar controls, cards, charts, and plain-English verdicts
```

| File | Job |
| --- | --- |
| `data_loader.py` | `create_sample_csv`, `ensure_sample_csv`, `clean_events`, `make_windows` |
| `stats_formulas.py` | The 5 formula functions listed below |
| `app.py` | User interface only, no statistics are calculated here |
| `.streamlit/config.toml` | Light colour theme |
| `requirements.txt` | Libraries: streamlit, pandas, numpy, scipy, plotly |

`scipy.stats` is used only for two lookups: `t.ppf` (t critical value) and `poisson.pmf`
(Poisson probability, which avoids overflow when computing x! for large x). Everything else is written
by hand with NumPy so each step matches the textbook.

---

## 2. Data preparation (`data_loader.py`)

**Cleaning — `clean_events()`**
- Delays are converted to milliseconds: ms × 1, seconds × 1,000, minutes × 60,000.
- A row is removed if it is blank, has an invalid timestamp, has a non-numeric delay, or has a negative delay.
- Missing values are **never** filled with averages. Filling would invent data and bias the results.
- Each removal reason is counted and shown under *See raw data & removed bad rows*.

**Time windows — `make_windows()`**
- `all_windows` (W windows): every window from the first to the last timestamp, **including windows with
  0 requests**. Dropping empty windows would make average traffic look higher and variance look smaller.
- `reg_windows` (m windows): only windows with at least *Min requests per window* requests. A percentile
  from 2–3 requests is too noisy to use in a regression.
- A window "meets the SLA" when its share of fast requests is at least the target % (default 95%).

---

## 3. The five statistical methods (`stats_formulas.py`)

### 3.1 Descriptive statistics & SLA pass rate — `descriptive_and_sla_summary()`

| Quantity | Formula |
| --- | --- |
| Mean | $\bar{y} = \frac{1}{N}\sum_{i=1}^{N} y_i$ |
| Sample standard deviation | $s = \sqrt{\frac{1}{N-1}\sum_{i=1}^{N}(y_i-\bar{y})^2}$ |
| Target percentile (e.g. p95) | `np.percentile(y, target_pct)` |
| Breach count | $B = \text{count}(y_i > T)$ |
| Breach probability | $P(\text{delay} > T) = \frac{B}{N}$ |
| Pass rate (complement rule) | $P(\text{delay} \le T) = 1 - \frac{B}{N}$ |

**Shown in:** top cards 1–3, Tab 1 summary table, Tab 2 histogram.

**Why p95 and not the mean?** Delay data is right-skewed: most requests are fast, a few are very slow.
The mean hides those slow requests; the 95th percentile shows what the slowest 5% of users experience.

**Guards:** N = 0 returns zeros; N < 2 gives s = 0.

---

### 3.2 Poisson arrival check — `poisson_check()`

| Quantity | Formula |
| --- | --- |
| Arrival rate | $\hat{\lambda} = \bar{x} = \frac{1}{W}\sum_{j=1}^{W} x_j$ |
| Sample variance of counts | $s_x^2 = \frac{1}{W-1}\sum_{j=1}^{W}(x_j-\bar{x})^2$ |
| Poisson probability | $P(X = x) = \frac{\lambda^x e^{-\lambda}}{x!}$ |
| Expected number of windows | $E_x = W \cdot P(X = x)$ |

**Shown in:** Tab 1 verdict and the "Actual traffic vs. steady random traffic" chart.

**How to interpret:** for a steady (constant-rate) Poisson process, mean = variance = λ. If the
variance is much larger than the mean, traffic comes in bursts (busy peaks, quiet nights), so planning
capacity for the average alone is not enough. The dashboard calls traffic "not steady" when
variance > 1.2 × λ.

**Chart readability:** when λ ≤ 20 each count 0, 1, 2, … gets its own bar; when λ > 20 counts are grouped
into about 18 bins and the Poisson probabilities inside each bin are summed.

**Guards:** W = 0, W < 2, and λ = 0 are handled without division by zero.

---

### 3.3 Sampling distribution & Central Limit Theorem — `clt_simulation()`

| Quantity | Formula |
| --- | --- |
| Mean of trial r | $\bar{x}_r = \frac{1}{n}\sum_{i=1}^{n} y_{r,i}$ |
| Simulated standard error | standard deviation (ddof = 1) of the 1,000 trial means |
| Theoretical standard error | $SE = \frac{s}{\sqrt{n}}$ |

**Shown in:** Tab 2, three histograms (n = 5, the selected n, n = 100) and the comparison table.

**How it works:** 1,000 random samples of size n are drawn with replacement (fixed seed 42). Even though
individual delays are skewed, the sample means become narrower and more bell-shaped as n grows. The
textbook guideline is n ≥ 30. The simulated SE should be close to s / √n.

---

### 3.4 Student's t confidence interval — `t_confidence_interval()`

$$\bar{y} \pm t_{\alpha/2,\,N-1}\cdot\frac{s}{\sqrt{N}}, \qquad \alpha = 1 - C$$

**Shown in:** Tab 2, "confident range for the true average speed".

**Why t and not z?** The true population standard deviation σ is unknown, so it is estimated by s.
The t distribution accounts for that extra uncertainty. For large N, t ≈ z.

**Key insight for the decision:** the confidence interval for the *mean* can sit well below the speed
limit while the *p95* is above it. That is why mean-only monitoring misses tail problems.

**Guard:** N < 2 returns a zero-width interval.

---

### 3.5 Simple linear regression & prediction interval — `simple_linear_regression()`

Data: one point per window in `reg_windows`, x = requests in the window, y = window p95 delay
(or window mean delay, chosen under Advanced settings).

| Quantity | Formula |
| --- | --- |
| Sums of squares | $S_{xx} = \sum(x_i-\bar{x})^2,\; S_{yy} = \sum(y_i-\bar{y})^2,\; S_{xy} = \sum(x_i-\bar{x})(y_i-\bar{y})$ |
| Slope | $b_1 = \frac{S_{xy}}{S_{xx}}$ |
| Intercept | $b_0 = \bar{y} - b_1\bar{x}$ |
| Fitted value & residual | $\hat{y}_i = b_0 + b_1x_i,\quad e_i = y_i - \hat{y}_i$ |
| Error sum of squares | $SSE = \sum e_i^2$ |
| Residual standard error | $s = \sqrt{\frac{SSE}{m-2}}$ |
| Coefficient of determination | $R^2 = 1 - \frac{SSE}{S_{yy}}$ |
| Correlation | $r = \text{sign}(b_1)\sqrt{R^2}$ |
| Mean response CI | $\hat{y}_0 \pm t_{\alpha/2,\,m-2}\cdot s\sqrt{\frac{1}{m} + \frac{(x_0-\bar{x})^2}{S_{xx}}}$ |
| Single-window prediction interval | $\hat{y}_0 \pm t_{\alpha/2,\,m-2}\cdot s\sqrt{1 + \frac{1}{m} + \frac{(x_0-\bar{x})^2}{S_{xx}}}$ |

**Shown in:** top card 4 ("Danger traffic limit"), Tab 3 verdict, model cards, scatter chart, residual chart.

**Danger limit and early warning**
- *Danger limit* = where the trend line crosses the speed limit: $x = \frac{T - b_0}{b_1}$, used only if
  $b_1 > 0$ and the point lies inside the observed traffic range.
- *Early warning* = first traffic level (on a 100-point grid) where the upper edge of the prediction
  interval reaches the speed limit. One busy window may already miss the SLA from here.

**Why is the prediction interval wider than the mean CI?** The extra "1 +" inside the square root adds the
random scatter of a single window around the line. The mean CI only covers uncertainty in the line itself.

**No extrapolation:** all bands are drawn only between the smallest and largest observed traffic.
Real queues slow down non-linearly near full capacity, so a straight line must not be extended.

**Residual plot:** residuals should scatter randomly around 0. A curve or a widening fan shape means the
straight-line model is too simple at high load.

**Guards:** m ≤ 2 or S_xx = 0 → "Not enough data"; negative slope → no crossing reported.

---

## 4. Where each method appears on the dashboard

| Method | Function | Dashboard location |
| --- | --- | --- |
| Descriptive stats & pass rate | `descriptive_and_sla_summary()` | Top cards 1–3, Tab 1 table, Tab 2 histogram |
| Poisson arrival check | `poisson_check()` | Tab 1 verdict and Poisson chart |
| Central Limit Theorem | `clt_simulation()` | Tab 2 three histograms and SE table |
| t confidence interval | `t_confidence_interval()` | Tab 2 confidence range chart |
| Linear regression & PI | `simple_linear_regression()` | Top card 4, Tab 3 |

---

## 5. Limitations

1. **Correlation is not causation.** Busy hours may also have other load (backups, batch jobs).
2. **Straight-line model.** Real congestion curves upward near full capacity; check the residual plot.
3. **No prediction beyond observed traffic.** The tool only describes the range seen in the data.
4. **Sample data is simulated.** `sample_data.csv` is generated with fixed seed 42 for repeatable demos.
   For the final report, replace it with a cited, anonymised real log.

---

## 6. Reproducibility

- `RANDOM_SEED = 42` is used for the sample data and the CLT simulation.
- The same CSV and settings always produce the same numbers.
- Run: `pip install -r requirements.txt` then `streamlit run app.py`.
