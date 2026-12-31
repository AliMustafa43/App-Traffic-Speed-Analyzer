"""
app.py — Food Delivery 95% Guarantee Calculator.

Single-page Streamlit application that:
1. Loads and cleans food delivery times (data_loader.py).
2. Splits records into 70% training and 30% independent validation sets.
3. Fits a Normal Distribution to training times and computes a reverse Z-score
   delivery promise for 90%, 95%, or 99% on-time targets (stats_formulas.py).
4. Validates the promise against held-out validation deliveries.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

import data_loader
import stats_formulas

# Color palette (consistent with .streamlit/config.toml light theme)
PRIMARY = "#4F46E5"
SLATE_DARK = "#0F172A"
SLATE_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"

TARGET_OPTIONS = {
    "90% on-time (max 10% late)": 0.90,
    "95% on-time (max 5% late)": 0.95,
    "99% on-time (max 1% late)": 0.99,
}

st.set_page_config(
    page_title="Food Delivery 95% Guarantee Calculator",
    layout="wide",
)

# Subtle, readable styling for a clean business application layout
st.markdown(
    """
    <style>
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .section-kicker {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #4F46E5;
            margin-bottom: 0.15rem;
        }
        .formula-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #4F46E5;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.75rem 0 1rem 0;
        }
        .promise-banner {
            background-color: #EEF2FF;
            border: 1px solid #C7D2FE;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            text-align: center;
        }
        .promise-number {
            font-size: 2.1rem;
            font-weight: 800;
            color: #3730A3;
            line-height: 1.15;
            margin: 0.2rem 0;
        }
        .promise-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig: go.Figure, title: str, x_label: str, y_label: str, height: int = 380) -> go.Figure:
    """Apply clean light styling and readable spacing to Plotly charts."""
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16, color=SLATE_DARK)),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=55, r=25, t=65, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        font=dict(color=SLATE_DARK),
    )
    fig.update_xaxes(title_text=x_label, showgrid=False, linecolor=GRID_COLOR)
    fig.update_yaxes(title_text=y_label, showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def metric_card(label: str, value: str, helper: str = "") -> None:
    """Render a clean bordered card without truncated arrows."""
    with st.container(border=True):
        st.caption(label)
        st.markdown(f"### {value}")
        if helper:
            st.caption(helper)


def render_viva_section() -> None:
    """Render the expandable university viva explanation and limitations section."""
    with st.expander("How does this project work?", expanded=False):
        st.markdown(
            """
            #### Core Concepts in Plain English

            - **What is a delivery-time promise?**
              It is the maximum delivery time a restaurant or app shows to a customer (for example,
              "Delivered within 42 minutes"). Setting it too short causes too many late orders; setting it
              too long makes the service look slow.
            - **What is a Normal Distribution?**
              It is a symmetric, bell-shaped probability curve where most values cluster near the average
              and very fast or very slow values are rarer. It is completely described by two numbers:
              the mean ($\\mu$) and the standard deviation ($\\sigma$).
            - **What is the mean ($\\mu$)?**
              The average delivery time across historical training orders — found by adding all training
              delivery times and dividing by the number of orders.
            - **What is the standard deviation ($\\sigma$)?**
              A measure of how spread out delivery times are around the mean. A small standard deviation
              means deliveries are consistent; a large standard deviation means times vary widely.
            - **What is a Z-score?**
              The number of standard deviations a delivery time sits above or below the mean:
              $Z = (T - \\mu) / \\sigma$.
            - **Why is the reverse Z-score used?**
              Usually, we know a value $T$ and look up its probability. Here we work backwards: we choose
              the on-time probability we want (90%, 95%, or 99%), find the one-sided Z-score from the
              standard Normal curve ($1.2816$, $1.6449$, or $2.3263$), and solve for the cutoff time
              $T = \\mu + z \\cdot \\sigma$. We use the one-sided 95% score ($1.6449$), not the two-sided
              $1.96$, because customers only complain when food arrives *late*, not *early*.
            - **Theoretical probability vs. empirical probability:**
              *Theoretical probability* is what the smooth Normal curve predicts ($P(X > T_{\\text{promise}})$).
              *Empirical probability* is the real percentage observed by counting how many actual
              validation deliveries took longer than the promised time.
            - **Why do we validate on separate records?**
              We calculate $\\mu$ and $\\sigma$ using only the 70% training split, then test the promise on
              the untouched 30% validation split. Testing on separate orders checks whether the promise
              holds up on unseen deliveries instead of grading the model on the exact data it memorized.

            #### Limitations to Keep in Mind

            - **The delivery data may not follow a Normal Distribution.** Real delivery times are often
              skewed or bounded, so the Normal curve can under- or over-predict extreme delays.
            - **The dataset may not represent all food delivery markets.** Delivery patterns differ across
              cities, cuisines, restaurant operations, and platforms.
            - **Historical performance does not guarantee future performance.** Traffic disruptions,
              weather events, holidays, or staffing shortages can shift future delivery times.
            - **A 95% model estimate does not mean every customer receives delivery on time.** Even when
              the model works well, a 95% target still allows roughly 5 out of every 100 orders to be late.
            """
        )


def load_active_dataset():
    """
    Load data/train.csv automatically at startup when available.
    Visitors can remove the preloaded dataset at any time and upload their own CSV,
    or reload data/train.csv again with one click.
    """
    has_default = data_loader.default_dataset_exists()

    if "use_default_csv" not in st.session_state:
        st.session_state["use_default_csv"] = True

    uploaded_file = None

    if has_default and st.session_state["use_default_csv"]:
        with st.container(border=True):
            bar_left, bar_right = st.columns([3.5, 1.2])
            with bar_left:
                st.markdown(
                    "**Active dataset:** `data/train.csv` *(preloaded automatically on startup)*"
                )
                st.caption(
                    "You can remove this dataset to upload your own CSV, or upload a replacement below."
                )
            with bar_right:
                if st.button("Remove dataset", width="stretch", key="remove_default_btn"):
                    st.session_state["use_default_csv"] = False
                    st.rerun()

            with st.expander("Upload a different CSV file instead", expanded=False):
                uploaded_file = st.file_uploader(
                    "Choose a CSV file containing a `Time_taken(min)` column",
                    type=["csv"],
                    key="alt_csv",
                )
    else:
        with st.container(border=True):
            st.subheader("Upload Food Delivery Dataset (`train.csv`)")
            if has_default:
                st.markdown(
                    "The preloaded `data/train.csv` dataset has been removed. Upload your own CSV below, "
                    "or restore the default dataset anytime."
                )
                if st.button("Reload default data/train.csv", key="reload_default_btn"):
                    st.session_state["use_default_csv"] = True
                    st.rerun()
            else:
                st.markdown(
                    "No local dataset was found at `data/train.csv`. Upload `train.csv` below to run the "
                    "calculator on real delivery records."
                )

            uploaded_file = st.file_uploader(
                "Choose a CSV file containing a `Time_taken(min)` column",
                type=["csv"],
                key="main_csv",
            )
            st.markdown(
                """
                **How to get the Kaggle dataset:**
                1. Open the public [Food Delivery Dataset on Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset).
                2. Download and extract the dataset archive to get `train.csv`.
                3. Upload `train.csv` using the button above (or save it locally as `data/train.csv`).
                """
            )

    if uploaded_file is not None:
        source_label = f"Uploaded CSV ({uploaded_file.name})"
        try:
            raw_df = data_loader.load_csv_file(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV file: {exc}")
            render_viva_section()
            st.stop()
        return raw_df, source_label

    if has_default and st.session_state["use_default_csv"]:
        source_label = "data/train.csv (preloaded dataset)"
        try:
            raw_df = data_loader.load_csv_file(data_loader.DEFAULT_DATA_PATH)
        except Exception as exc:
            st.error(f"Could not read `data/train.csv`: {exc}")
            render_viva_section()
            st.stop()
        return raw_df, source_label

    # No file available yet — stop cleanly without showing fabricated results
    st.info("Upload a CSV file above to calculate delivery guarantees.")
    render_viva_section()
    st.stop()


# ==============================================================================
# PAGE HEADER
# ==============================================================================
st.title("Food Delivery 95% Guarantee Calculator")
st.caption(
    "Calculate a data-driven delivery promise using historical delivery times and the Normal Distribution."
)

# ==============================================================================
# LOAD, CLEAN, AND SPLIT DATA
# ==============================================================================
raw_df, data_source_label = load_active_dataset()

try:
    cleaned_df, audit = data_loader.clean_delivery_data(raw_df)
    split = data_loader.split_train_validation(cleaned_df, train_ratio=0.70, seed=data_loader.RANDOM_SEED)
    train_params = stats_formulas.calculate_normal_parameters(split["training_times"])
except ValueError as exc:
    st.error(str(exc))
    render_viva_section()
    st.stop()

training_times = split["training_times"]
validation_times = split["validation_times"]
mu = train_params["mu"]
sigma = train_params["sigma"]

# ==============================================================================
# SECTION 1 — YOUR DELIVERY DATA
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Section 1</div>', unsafe_allow_html=True)
st.header("Your Delivery Data")
st.markdown(f"**Data source:** `{data_source_label}` &nbsp;·&nbsp; **Split method:** {split['split_method']}")

row1_c1, row1_c2, row1_c3 = st.columns(3)
with row1_c1:
    metric_card(
        "Total original records",
        f"{audit['raw_rows']:,}",
        f"{audit['original_columns']} columns in CSV · using Time_taken(min)",
    )
with row1_c2:
    metric_card(
        "Valid records after cleaning",
        f"{audit['valid_rows']:,}",
        f"Removed {audit['removed_rows']:,} invalid, missing, or non-positive row(s)",
    )
with row1_c3:
    metric_card(
        "Training records (70%)",
        f"{split['train_count']:,}",
        "Used to calculate mean and standard deviation",
    )

row2_c1, row2_c2, row2_c3 = st.columns(3)
with row2_c1:
    metric_card(
        "Validation records (30%)",
        f"{split['validation_count']:,}",
        "Held out · never used to estimate μ or σ",
    )
with row2_c2:
    metric_card(
        "Mean delivery time (μ)",
        f"{mu:.2f} min",
        "Average delivery time in training data",
    )
with row2_c3:
    metric_card(
        "Standard deviation (σ)",
        f"{sigma:.2f} min",
        "Typical spread around the training mean",
    )

with st.expander("View data cleaning summary", expanded=False):
    cleaning_table = pd.DataFrame(
        [
            ("Original rows in CSV", f"{audit['raw_rows']:,}"),
            ("Removed — missing or blank delivery time", f"{audit['missing_rows']:,}"),
            ("Removed — invalid or non-numeric delivery time", f"{audit['invalid_numeric_rows']:,}"),
            ("Removed — zero or negative delivery time", f"{audit['zero_or_negative_rows']:,}"),
            ("Total removed rows", f"{audit['removed_rows']:,}"),
            ("Valid positive records kept", f"{audit['valid_rows']:,}"),
        ],
        columns=["Cleaning step", "Rows"],
    )
    st.dataframe(cleaning_table, width="stretch", hide_index=True)
    st.caption(
        "Missing values are removed rather than replaced with averages, and genuine slow deliveries are kept "
        "so late-delivery risk is not understated."
    )

# ==============================================================================
# SECTION 2 — UNDERSTANDING DELIVERY TIMES
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Section 2</div>', unsafe_allow_html=True)
st.header("Understanding Delivery Times")

# Histogram of training delivery times with fitted Normal PDF curve and vertical mean line
x_min = max(0.0, float(np.min(training_times)) - 2.0)
x_max = float(np.max(training_times)) + 2.0
x_curve = np.linspace(x_min, x_max, 300)
y_curve = norm.pdf(x_curve, loc=mu, scale=sigma)

hist_fig = go.Figure()
hist_fig.add_trace(
    go.Histogram(
        x=training_times,
        histnorm="probability density",
        nbinsx=35,
        name="Actual training deliveries",
        marker_color="#93C5FD",
        marker_line=dict(color="#3B82F6", width=1),
        opacity=0.82,
    )
)
hist_fig.add_trace(
    go.Scatter(
        x=x_curve,
        y=y_curve,
        mode="lines",
        name=f"Fitted Normal curve (μ={mu:.2f}, σ={sigma:.2f})",
        line=dict(color=PRIMARY, width=3),
    )
)
hist_fig.add_vline(
    x=mu,
    line_dash="dash",
    line_width=2.2,
    line_color=SLATE_DARK,
)
hist_fig.add_annotation(
    x=mu,
    y=0.95,
    yref="paper",
    xanchor="left",
    xshift=6,
    text=f"Mean = {mu:.2f} min",
    showarrow=False,
    font=dict(color=SLATE_DARK, size=12),
    bgcolor="rgba(255,255,255,0.92)",
)

st.plotly_chart(
    style_chart(
        hist_fig,
        "Training Delivery Times vs. Fitted Normal Distribution",
        "Delivery time (minutes)",
        "Probability density",
        height=390,
    ),
    width="stretch",
)

st.markdown(
    f"Across the **{split['train_count']:,} training orders**, the average delivery takes **{mu:.2f} minutes** "
    f"(the **mean**), and individual orders typically vary by about **{sigma:.2f} minutes** around that average "
    f"(the **standard deviation**). Notice how closely the blue bars follow the purple bell curve: a symmetrical "
    f"bell shape supports the Normal assumption, while lopsided peaks or heavy tails mean the curve is only an "
    f"approximation."
)

# Expandable Normal Q-Q plot
with st.expander("Open Normal Q-Q Plot (Visual Normality Check)", expanded=False):
    qq = stats_formulas.calculate_normal_qq_data(training_times)
    th_q = qq["theoretical_quantiles"]
    ord_v = qq["ordered_values"]
    ref_line = qq["reference_line"]

    # Keep browser rendering crisp on large datasets while preserving exact endpoints
    if len(th_q) > 1500:
        sample_idx = np.unique(np.linspace(0, len(th_q) - 1, 1500, dtype=int))
        th_plot, ord_plot, ref_plot = th_q[sample_idx], ord_v[sample_idx], ref_line[sample_idx]
    else:
        th_plot, ord_plot, ref_plot = th_q, ord_v, ref_line

    qq_fig = go.Figure()
    qq_fig.add_trace(
        go.Scatter(
            x=th_plot,
            y=ord_plot,
            mode="markers",
            name="Training delivery times",
            marker=dict(color=PRIMARY, size=5, opacity=0.65),
        )
    )
    qq_fig.add_trace(
        go.Scatter(
            x=[float(th_q[0]), float(th_q[-1])],
            y=[float(ref_line[0]), float(ref_line[-1])],
            mode="lines",
            name="Normal reference line",
            line=dict(color=RED, width=2.2, dash="dash"),
        )
    )
    st.plotly_chart(
        style_chart(
            qq_fig,
            "Normal Q-Q Plot of Training Delivery Times",
            "Theoretical Normal quantiles (Z-scores)",
            "Observed delivery time (minutes)",
            height=360,
        ),
        width="stretch",
    )
    st.caption(
        "How to read this chart: if delivery times follow a Normal Distribution, the dots stay close to the "
        "red dashed straight line. Curving or bending away from the line — especially at the lower-left or "
        "upper-right tails — indicates skewness or heavier/lighter tails, meaning the Normal model may miss "
        "some real-world delays."
    )

# ==============================================================================
# SECTION 3 — DELIVERY GUARANTEE CALCULATOR
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Section 3</div>', unsafe_allow_html=True)
st.header("Delivery Guarantee Calculator")

selected_label = st.radio(
    "Choose your on-time delivery target:",
    options=list(TARGET_OPTIONS.keys()),
    index=1,  # Default to 95%
    horizontal=True,
)
target_prob = TARGET_OPTIONS[selected_label]

promise = stats_formulas.calculate_delivery_promise(mu, sigma, target_prob)
z_score = promise["z_score"]
exact_promise = promise["exact_promise"]
rounded_promise = promise["rounded_promise"]
target_on_time_pct = promise["target_on_time_pct"]
target_late_rate = promise["target_late_rate"]
target_late_pct = promise["target_late_pct"]

# Highlighted promise banner + supporting metrics
calc_left, calc_right = st.columns([1.2, 2.2])
with calc_left:
    st.markdown(
        f"""
        <div class="promise-banner">
            <div class="promise-label">Recommended Delivery Promise ({target_on_time_pct:.0f}% Target)</div>
            <div class="promise-number">{rounded_promise} minutes</div>
            <div class="promise-label">Rounded up from {exact_promise:.2f} min</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with calc_right:
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        metric_card("Target on-time", f"{target_on_time_pct:.0f}%")
    with p2:
        metric_card("Reverse Z-score", f"{z_score:.4f}")
    with p3:
        metric_card("Training mean (μ)", f"{mu:.2f} min")
    with p4:
        metric_card("Training std dev (σ)", f"{sigma:.2f} min")

# Mathematical substitution box
st.markdown(
    f"""
    <div class="formula-box">
        <strong>Formula &amp; Substitution:</strong><br>
        <code>T = μ + z × σ</code><br>
        <code>T = {mu:.2f} + ({z_score:.4f} × {sigma:.2f}) = {exact_promise:.2f} minutes</code>
        &nbsp;→&nbsp; <strong>Rounded up to {rounded_promise} minutes</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"**Why the reverse Z-score is used:** Instead of guessing a delivery promise and checking how often it "
    f"fails, we start with our desired **{target_on_time_pct:.0f}%** on-time probability and look up the "
    f"one-sided Z-score (**{z_score:.4f}**) that puts {target_on_time_pct:.0f}% of the Normal curve below the "
    f"cutoff. Multiplying by the standard deviation and adding the mean gives **{exact_promise:.2f} minutes**, "
    f"which we round **up** to **{rounded_promise} minutes** so customers get a whole-minute promise without "
    f"raising the theoretical late risk."
)

st.info(
    "**Theoretical promise vs. operational guarantee:** This number is a statistical delivery promise estimated "
    "from historical data under a Normal model — not an operational guarantee that every order will arrive on "
    "time. Real-world operations still face unexpected traffic, weather, and kitchen delays."
)

# ==============================================================================
# SECTION 4 — DOES THE PROMISE WORK?
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Section 4</div>', unsafe_allow_html=True)
st.header("Does the Promise Work?")
st.caption(
    f"Tested on the {split['validation_count']:,} independent validation orders. "
    f"An order is counted as late only if delivery time > {rounded_promise} minutes "
    f"(orders arriving at or before {rounded_promise} minutes are on time)."
)

predicted_late = stats_formulas.calculate_predicted_late_rate(rounded_promise, mu, sigma)
predicted_late_pct = predicted_late * 100.0
actual_stats = stats_formulas.calculate_actual_late_rate(validation_times, rounded_promise)
actual_late = actual_stats["actual_late"]
actual_late_pct = actual_stats["actual_late_pct"]
late_count = actual_stats["late_count"]
total_val = actual_stats["total_validation"]

target_met = actual_late <= (target_late_rate + 1e-12)

v1, v2, v3, v4 = st.columns(4)
with v1:
    metric_card(
        "Normal model predicted late",
        f"{predicted_late_pct:.2f}%",
        f"Theoretical P(X > {rounded_promise} min)",
    )
with v2:
    metric_card(
        "Actual validation late",
        f"{actual_late_pct:.2f}%",
        f"Target max late: {target_late_pct:.0f}%",
    )
with v3:
    metric_card(
        "Late orders in validation",
        f"{late_count:,}",
        f"Arrived strictly after {rounded_promise} min",
    )
with v4:
    metric_card(
        "Total validation orders",
        f"{total_val:,}",
        f"{actual_stats['on_time_count']:,} arrived on time ({actual_stats['actual_on_time_pct']:.2f}%)",
    )

# Visual comparison chart: Predicted vs Actual late rate
actual_bar_color = GREEN if target_met else RED
comp_fig = go.Figure()
comp_fig.add_trace(
    go.Bar(
        x=["Normal Model Predicted Late", "Actual Validation Late"],
        y=[predicted_late_pct, actual_late_pct],
        text=[f"{predicted_late_pct:.2f}%", f"{actual_late_pct:.2f}%"],
        textposition="outside",
        marker_color=[PRIMARY, actual_bar_color],
        width=0.45,
        showlegend=False,
    )
)
comp_fig.add_hline(
    y=target_late_pct,
    line_dash="dash",
    line_color=AMBER,
    line_width=2.2,
    annotation_text=f"Selected max late target ({target_late_pct:.0f}%)",
    annotation_position="top right",
)
y_upper = max(predicted_late_pct, actual_late_pct, target_late_pct) * 1.28 + 0.5
comp_fig.update_yaxes(range=[0, y_upper])

st.plotly_chart(
    style_chart(
        comp_fig,
        f"Predicted vs. Actual Late Delivery Rate at {rounded_promise}-Minute Promise",
        "",
        "Late deliveries (%)",
        height=340,
    ),
    width="stretch",
)

# Clear, plain-English conclusion (always using real computed values)
if target_met:
    st.success(
        f"**Target met in this validation sample.** At a **{rounded_promise}-minute** promise, the Normal "
        f"model predicts **{predicted_late_pct:.2f}%** late deliveries. In the separate validation records, "
        f"the observed late rate was **{actual_late_pct:.2f}%** ({late_count:,} out of {total_val:,} orders), "
        f"which is at or below the **{target_late_pct:.0f}%** late target."
    )
    if actual_late > predicted_late + 1e-4:
        st.warning(
            f"Although the {target_late_pct:.0f}% late target was met overall, actual late deliveries "
            f"({actual_late_pct:.2f}%) were slightly higher than the Normal model predicted "
            f"({predicted_late_pct:.2f}%). Check the histogram and Q-Q plot above for tail differences."
        )
else:
    st.error(
        f"**Target missed in this validation sample.** At a **{rounded_promise}-minute** promise, the Normal "
        f"model predicts **{predicted_late_pct:.2f}%** late deliveries. In the separate validation records, "
        f"the observed late rate was **{actual_late_pct:.2f}%** ({late_count:,} out of {total_val:,} orders). "
        f"The Normal model underestimated late deliveries in this sample, so the proposed promise did not "
        f"meet the {target_on_time_pct:.0f}% on-time target."
    )

st.caption(
    "Important: Matching or missing a single percentage target does not prove whether the data follows a "
    "Normal Distribution, and historical validation performance does not guarantee future delivery results."
)

# ==============================================================================
# UNIVERSITY VIVA EXPLANATION
# ==============================================================================
st.divider()
render_viva_section()
