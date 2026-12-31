"""
app.py — Food Delivery 95% Guarantee Calculator.

Single-page, beginner-friendly Streamlit application that tells one clear story:
1. Load and clean historical food delivery records (70% earlier model data, 30% later test data).
2. Visualize delivery times against a fitted Normal Distribution curve (plus expandable Q-Q plot).
3. Calculate an initial delivery promise using the Normal Distribution and Reverse Z-Score.
4. Test that Normal promise on later orders and see why it can be too optimistic.
5. Count actual earlier training orders to find a better empirical whole-minute promise.
6. Test both promises side-by-side on the same untouched later orders.
7. Explain every concept and limitation in plain English for a university viva.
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
BLUE_BAR = "#93C5FD"
BLUE_LINE = "#3B82F6"
SLATE_DARK = "#0F172A"
GRID_COLOR = "#E2E8F0"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"

TARGET_OPTIONS = {
    "90% of orders": 0.90,
    "95% of orders": 0.95,
    "99% of orders": 0.99,
}

st.set_page_config(
    page_title="Food Delivery 95% Guarantee Calculator",
    layout="wide",
)

# Clean, readable styling for a polished single-page business app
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
        .promise-banner-green {
            background-color: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            text-align: center;
        }
        .promise-banner-red {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            text-align: center;
        }
        .promise-number {
            font-size: 2.05rem;
            font-weight: 800;
            color: #3730A3;
            line-height: 1.15;
            margin: 0.2rem 0;
        }
        .promise-number-green {
            font-size: 2.05rem;
            font-weight: 800;
            color: #065F46;
            line-height: 1.15;
            margin: 0.2rem 0;
        }
        .promise-number-red {
            font-size: 2.05rem;
            font-weight: 800;
            color: #991B1B;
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
        template="plotly_white",
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16, color=SLATE_DARK)),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=55, r=25, t=70, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        font=dict(color=SLATE_DARK),
    )
    fig.update_xaxes(title_text=x_label, showgrid=False, linecolor=GRID_COLOR)
    fig.update_yaxes(title_text=y_label, showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    return fig


def metric_card(label: str, value: str, helper: str = "") -> None:
    """Render a clean bordered summary card."""
    with st.container(border=True):
        st.caption(label)
        st.markdown(f"### {value}")
        if helper:
            st.caption(helper)


def render_viva_section() -> None:
    """Render the expandable plain-English viva explanation and limitations section."""
    with st.expander("Understand the Project in Simple Words", expanded=False):
        st.markdown(
            """
            #### How the Whole Project Works in One Paragraph

            > We collect delivery records. We calculate the average and variation. Normal Distribution gives us
            > an initial promise. We check it against later orders. If the result is below our target, we use
            > actual training orders to find a better threshold and test that threshold on the later orders.

            #### Key Terms Explained Simply

            1. **Mean ($\\mu$):** Average delivery time.
            2. **Standard Deviation ($\\sigma$):** How much delivery times vary around the average.
            3. **Normal Distribution:** A bell-shaped pattern showing where delivery times are concentrated.
            4. **Z-Score:** Tells how far a delivery time is from the average (in standard deviation steps).
            5. **Reverse Z-Score:** Starts with the required percentage (such as 95%) and works backwards to
               calculate a delivery time ($T = \\mu + z \\times \\sigma$).
            6. **Empirical Probability:** Counts actual orders to find the percentage that arrived on time
               (without assuming a bell curve).
            7. **Training data:** Earlier orders (70%) used to calculate the Normal model and the actual-data
               empirical threshold.
            8. **Validation data:** Later orders (30%) kept separate to test both results fairly.

            #### Important Limitations

            - **Real delivery data may not be perfectly Normal.** Actual delivery times can have more slow
              orders than a smooth bell curve predicts.
            - **One dataset does not represent every market.** Delivery speed varies by city, restaurant,
              traffic, and weather.
            - **Historical test results do not guarantee future delivery performance.** A sudden storm,
              holiday rush, or staffing shortage can change future delivery times.
            - **A 95% promise does not mean 100% of orders arrive on time.** Even when the 95% target is
              met, roughly 5 out of every 100 orders can still arrive late.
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
                    "**Active dataset:** `data/train.csv` *(preloaded automatically at startup)*"
                )
                st.caption(
                    "Remove this dataset if you want to upload your own CSV, or upload a replacement below."
                )
            with bar_right:
                if st.button("Remove dataset", key="remove_default_btn"):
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

    # Stop cleanly without showing fabricated numbers
    st.info("Upload a CSV file above to calculate delivery guarantees.")
    render_viva_section()
    st.stop()


# ==============================================================================
# PAGE HEADER
# ==============================================================================
st.title("Food Delivery 95% Guarantee Calculator")
st.caption("Use past food deliveries to find a realistic delivery-time promise.")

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
# SECTION 1 — OUR DELIVERY RECORDS
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 1</div>', unsafe_allow_html=True)
st.header("Our Delivery Records")
st.markdown(
    "We use the earlier 70% of orders to calculate the promise. "
    "We keep the later 30% separate to check whether our result works."
)
st.caption(f"Data source: `{data_source_label}` · {split['split_method']}")

r1_c1, r1_c2, r1_c3 = st.columns(3)
with r1_c1:
    metric_card(
        "Total orders",
        f"{audit['raw_rows']:,}",
        f"All records in the dataset ({audit['valid_rows']:,} valid after cleaning)",
    )
with r1_c2:
    metric_card(
        "Model data (earlier 70%)",
        f"{split['train_count']:,}",
        "Earlier orders used to calculate the promise",
    )
with r1_c3:
    metric_card(
        "Test data (later 30%)",
        f"{split['validation_count']:,}",
        "Later orders kept aside to check the promise",
    )

r2_c1, r2_c2, r2_c3 = st.columns(3)
with r2_c1:
    metric_card(
        "Mean (average delivery time)",
        f"{mu:.2f} min",
        "Average delivery time in model data",
    )
with r2_c2:
    metric_card(
        "Standard deviation",
        f"{sigma:.2f} min",
        "How much delivery times vary around the average",
    )
with r2_c3:
    metric_card(
        "Removed invalid rows",
        f"{audit['removed_rows']:,}",
        "Missing, non-numeric, zero, or negative entries removed",
    )

with st.expander("View data cleaning details", expanded=False):
    cleaning_table = pd.DataFrame(
        [
            ("Original rows in CSV", f"{audit['raw_rows']:,}"),
            ("Removed — missing or blank delivery time", f"{audit['missing_rows']:,}"),
            ("Removed — invalid or non-numeric delivery time", f"{audit['invalid_numeric_rows']:,}"),
            ("Removed — zero or negative delivery time", f"{audit['zero_or_negative_rows']:,}"),
            ("Total removed rows", f"{audit['removed_rows']:,}"),
            ("Valid positive orders kept", f"{audit['valid_rows']:,}"),
        ],
        columns=["Cleaning step", "Rows"],
    )
    st.dataframe(cleaning_table, hide_index=True)
    st.caption(
        "We never replace missing values with averages, and we never delete genuinely slow deliveries."
    )

# ==============================================================================
# SECTION 2 — HOW LONG DO DELIVERIES TAKE?
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 2</div>', unsafe_allow_html=True)
st.header("How Long Do Deliveries Take?")

# Pre-bin the histogram in Python and pass plain lists so Plotly never emits
# binary 'bdata' arrays that can render blank on older Streamlit frontends.
min_t = float(np.min(training_times))
max_t = float(np.max(training_times))
span = max_t - min_t
if span <= 60.0 and np.allclose(training_times, np.round(training_times)):
    bin_edges = np.arange(np.floor(min_t) - 0.5, np.ceil(max_t) + 1.5, 1.0)
else:
    bin_edges = np.linspace(min_t, max_t, 36)

hist_density, edges = np.histogram(training_times, bins=bin_edges, density=True)
bin_centers = (edges[:-1] + edges[1:]) / 2.0
bin_widths = np.diff(edges)

x_curve = np.linspace(max(0.0, min_t - 2.0), max_t + 2.0, 250)
y_curve = norm.pdf(x_curve, loc=mu, scale=sigma)

hist_fig = go.Figure()
hist_fig.add_trace(
    go.Bar(
        x=bin_centers.tolist(),
        y=hist_density.tolist(),
        width=(bin_widths * 0.92).tolist(),
        name="Actual delivery times (model data)",
        marker_color=BLUE_BAR,
        marker_line=dict(color=BLUE_LINE, width=1),
        opacity=0.88,
        hovertemplate="Delivery time: %{x:.1f} min<br>Density: %{y:.4f}<extra></extra>",
    )
)
hist_fig.add_trace(
    go.Scatter(
        x=x_curve.tolist(),
        y=y_curve.tolist(),
        mode="lines",
        name=f"Normal curve (Mean = {mu:.2f}, Std Dev = {sigma:.2f})",
        line=dict(color=PRIMARY, width=3),
    )
)
hist_fig.add_vline(x=float(mu), line_dash="dash", line_width=2.2, line_color=SLATE_DARK)
hist_fig.add_annotation(
    x=float(mu),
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
        "Actual Delivery Times vs. Fitted Normal Curve",
        "Delivery time (minutes)",
        "Probability density",
        height=390,
    )
)

st.markdown(
    "The blue bars show actual delivery times. The purple line shows the **Normal curve**. "
    "The curve helps us estimate how many orders should arrive before a selected time."
)
st.markdown(
    f"- **Mean ({mu:.2f} min):** Mean is the average delivery time.\n"
    f"- **Standard deviation ({sigma:.2f} min):** Standard deviation tells us whether delivery times are "
    f"mostly close to the average or spread out."
)

# Expandable Normal Q-Q Plot
with st.expander("Check Whether the Normal Curve Matches Our Data", expanded=False):
    qq = stats_formulas.calculate_normal_qq_data(training_times)
    th_q = qq["theoretical_quantiles"]
    ord_v = qq["ordered_values"]
    ref_line = qq["reference_line"]

    # Sample evenly across ordered quantiles for fast, crisp browser rendering
    if len(th_q) > 1000:
        sample_idx = np.unique(np.linspace(0, len(th_q) - 1, 1000, dtype=int))
        th_plot = th_q[sample_idx].tolist()
        ord_plot = ord_v[sample_idx].tolist()
    else:
        th_plot = th_q.tolist()
        ord_plot = ord_v.tolist()

    qq_fig = go.Figure()
    qq_fig.add_trace(
        go.Scatter(
            x=th_plot,
            y=ord_plot,
            mode="markers",
            name="Actual delivery times",
            marker=dict(color=PRIMARY, size=5, opacity=0.65),
        )
    )
    qq_fig.add_trace(
        go.Scatter(
            x=[float(th_q[0]), float(th_q[-1])],
            y=[float(ref_line[0]), float(ref_line[-1])],
            mode="lines",
            name="Straight Normal reference line",
            line=dict(color=RED, width=2.2, dash="dash"),
        )
    )
    st.plotly_chart(
        style_chart(
            qq_fig,
            "Normal Q-Q Plot (Actual Times vs. Straight Normal Line)",
            "Expected Normal Z-score",
            "Actual delivery time (minutes)",
            height=360,
        )
    )
    st.caption(
        "If most dots follow the straight line, the Normal curve is a reasonable match. "
        "If the dots bend away, especially at the ends, the model may not describe very slow deliveries accurately."
    )

# ==============================================================================
# SECTION 3 — CALCULATE THE DELIVERY PROMISE (NORMAL DISTRIBUTION)
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 3</div>', unsafe_allow_html=True)
st.header("Calculate the Delivery Promise")

selected_label = st.radio(
    "How many orders should arrive on time?",
    options=list(TARGET_OPTIONS.keys()),
    index=1,  # Default to 95% of orders
    horizontal=True,
)
target_prob = TARGET_OPTIONS[selected_label]

# A. Normal Distribution & Reverse Z-Score calculation
promise = stats_formulas.calculate_delivery_promise(mu, sigma, target_prob)
z_score = promise["z_score"]
exact_promise = promise["exact_promise"]
normal_rounded = promise["rounded_promise"]
target_on_time_pct = promise["target_on_time_pct"]
target_late_rate = promise["target_late_rate"]
target_late_pct = promise["target_late_pct"]

# Theoretical Normal late probability at the rounded-up Normal promise
predicted_late = stats_formulas.calculate_predicted_late_rate(normal_rounded, mu, sigma)
predicted_late_pct = predicted_late * 100.0

# Empirical validation of the Normal promise on untouched later orders
normal_val = stats_formulas.calculate_actual_late_rate(validation_times, normal_rounded)
normal_target_met = normal_val["actual_late"] <= (target_late_rate + 1e-12)

# B. Empirical threshold from actual training orders (never uses validation data)
empirical_train = stats_formulas.calculate_empirical_threshold(training_times, target_prob)
empirical_min = empirical_train["smallest_whole_minute"]
empirical_train_pct = empirical_train["training_on_time_percentage"]
empirical_train_count = empirical_train["training_on_time_count"]
empirical_train_total = empirical_train["training_total"]

# Independent validation of the empirical promise on the SAME untouched later orders
empirical_val = stats_formulas.calculate_actual_late_rate(validation_times, empirical_min)
empirical_target_met = empirical_val["actual_late"] <= (target_late_rate + 1e-12)

st.subheader(f"A. Normal Distribution Estimate ({target_on_time_pct:.0f}th Percentile)")

calc_left, calc_right = st.columns([1.25, 2.25])
with calc_left:
    st.markdown(
        f"""
        <div class="promise-banner">
            <div class="promise-label">Normal Model Promise ({target_on_time_pct:.0f}% Target)</div>
            <div class="promise-number">{normal_rounded} minutes</div>
            <div class="promise-label">Exact: {exact_promise:.2f} min → rounded up</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with calc_right:
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        metric_card("Selected target", f"{target_on_time_pct:.0f}%")
    with p2:
        metric_card("Z-Score", f"{z_score:.4f}")
    with p3:
        metric_card("Mean (μ)", f"{mu:.2f} min")
    with p4:
        metric_card("Std Dev (σ)", f"{sigma:.2f} min")

st.markdown(
    f"""
    <div class="formula-box">
        <strong>Step-by-Step Reverse Z-Score Formula:</strong><br>
        <code>Delivery Time (T) = Mean + (Z-Score × Standard Deviation)</code><br>
        <code>T = {mu:.2f} + ({z_score:.4f} × {sigma:.2f}) = {exact_promise:.2f} minutes</code>
        &nbsp;→&nbsp; <strong>Rounded up to {normal_rounded} minutes</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

if abs(target_prob - 0.95) < 1e-9:
    st.markdown(
        "We start with the percentage we want and work backwards to find the delivery time. "
        "For a 95% target, the **Z-Score** is **1.645**. We use this value because we want 95% of orders "
        "before the time limit and allow 5% to be late."
    )
else:
    st.markdown(
        f"We start with the percentage we want and work backwards to find the delivery time. "
        f"For a {target_on_time_pct:.0f}% target, the **Z-Score** is **{z_score:.3f}** "
        f"(for a 95% target, it is 1.645). We use this value because we want {target_on_time_pct:.0f}% of "
        f"orders before the time limit and allow {target_late_pct:.0f}% to be late."
    )

st.caption(
    "Note: This is a statistical estimate from past deliveries — not a permanent operational guarantee."
)

# ==============================================================================
# SECTION 4 — DID THE PROMISE WORK ON LATER ORDERS?
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 4</div>', unsafe_allow_html=True)
st.header("Did the Promise Work on Later Orders?")
st.markdown(
    "We kept these later orders separate while calculating the Normal model. "
    f"Now we check how many actually arrived within the promised **{normal_rounded} minutes** "
    f"(an order is late only when delivery time is greater than {normal_rounded} minutes)."
)

v1, v2, v3, v4 = st.columns(4)
with v1:
    metric_card(
        "Late orders expected by the Normal model",
        f"{predicted_late_pct:.2f}%",
        f"Expected on-time: {100.0 - predicted_late_pct:.2f}%",
    )
with v2:
    metric_card(
        "Late orders found in actual test data",
        f"{normal_val['actual_late_pct']:.2f}%",
        f"Actual on-time: {normal_val['actual_on_time_pct']:.2f}%",
    )
with v3:
    metric_card(
        "Orders that arrived late",
        f"{normal_val['late_count']:,}",
        f"Delivered after {normal_rounded} minutes",
    )
with v4:
    metric_card(
        "Total test orders",
        f"{normal_val['total_validation']:,}",
        f"{normal_val['on_time_count']:,} arrived on time",
    )

# Visual comparison chart: Predicted vs Actual late rate at the Normal promise
normal_bar_color = GREEN if normal_target_met else RED
comp_fig = go.Figure()
comp_fig.add_trace(
    go.Bar(
        x=[
            "Late orders expected by<br>the Normal model",
            "Late orders found in<br>actual test data",
        ],
        y=[float(predicted_late_pct), float(normal_val["actual_late_pct"])],
        text=[f"{predicted_late_pct:.2f}%", f"{normal_val['actual_late_pct']:.2f}%"],
        textposition="outside",
        marker_color=[PRIMARY, normal_bar_color],
        width=0.42,
        showlegend=False,
    )
)
comp_fig.add_hline(
    y=float(target_late_pct),
    line_dash="dash",
    line_color=AMBER,
    line_width=2.2,
    annotation_text=f"Allowed late limit ({target_late_pct:.0f}%)",
    annotation_position="top right",
)
y_upper_1 = max(predicted_late_pct, normal_val["actual_late_pct"], target_late_pct) * 1.28 + 0.5
comp_fig.update_yaxes(range=[0, float(y_upper_1)])

st.plotly_chart(
    style_chart(
        comp_fig,
        f"Normal Model ({normal_rounded} min): Expected vs. Actual Late Orders",
        "",
        "Late orders (%)",
        height=340,
    )
)

if normal_target_met:
    st.success("The promise met the selected target in this test sample. This does not guarantee future results.")
else:
    st.error(
        "The Normal model expected fewer late deliveries than actually happened. "
        "This means the model was too optimistic for the slower orders in our data."
    )

# Plain-English explanation of why the Normal estimate fell short (e.g., 42 minutes)
if empirical_min > normal_rounded:
    st.subheader(f"Why Did We Need More Than {normal_rounded} Minutes?")
    st.warning(
        f"The Normal Distribution estimated **{normal_rounded} minutes** for our **{target_on_time_pct:.0f}%** "
        f"target. But when we checked later delivery orders, only **{normal_val['actual_on_time_pct']:.2f}%** "
        f"arrived on time. This means actual deliveries had more delays than the Normal model expected. "
        f"We then checked the earlier training orders and found that **{empirical_min} minutes** was the "
        f"first whole-minute limit to reach **{target_on_time_pct:.0f}%**."
    )
elif not normal_target_met:
    st.subheader(f"Why Did {normal_rounded} Minutes Miss the Target?")
    st.warning(
        f"The Normal Distribution estimated **{normal_rounded} minutes** for our **{target_on_time_pct:.0f}%** "
        f"target, and the earlier training orders also reached {target_on_time_pct:.0f}% at **{empirical_min} minutes** "
        f"({empirical_train_pct:.2f}% on time). However, on the later test orders, only "
        f"**{normal_val['actual_on_time_pct']:.2f}%** arrived on time ({normal_val['actual_late_pct']:.2f}% late) — "
        f"showing that later orders had slightly more delays than earlier orders."
    )

# ==============================================================================
# SECTION 5 — FIND A BETTER TIME USING ACTUAL ORDERS (EMPIRICAL PROBABILITY)
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 5</div>', unsafe_allow_html=True)
st.header("Find a Better Time Using Actual Orders")
st.subheader("B. Promise Found From Actual Training Data (Empirical Probability)")

st.markdown(
    "Instead of using the Normal bell curve again, we count the **actual earlier training orders** directly. "
    "Starting from the smallest whole minute, we increase the limit by 1 minute at a time and stop at the "
    f"first whole minute where at least **{target_on_time_pct:.0f}%** of earlier training orders arrived on time "
    "(delivery time ≤ promise). We never look at the later test orders during this step."
)

emp_left, emp_right = st.columns([1.25, 2.25])
with emp_left:
    st.markdown(
        f"""
        <div class="promise-banner-green">
            <div class="promise-label">Actual-Data Promise ({target_on_time_pct:.0f}% Target)</div>
            <div class="promise-number-green">{empirical_min} minutes</div>
            <div class="promise-label">Found by counting earlier training orders</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with emp_right:
    e1, e2 = st.columns(2)
    with e1:
        metric_card(
            "Smallest whole minute reaching target",
            f"{empirical_min} minutes",
            f"First whole minute ≥ {target_on_time_pct:.0f}% on model data",
        )
    with e2:
        metric_card(
            "Earlier training orders on time",
            f"{empirical_train_pct:.2f}%",
            f"{empirical_train_count:,} of {empirical_train_total:,} training orders ≤ {empirical_min} min",
        )

# Dynamic minute-by-minute check table on earlier training orders
low_check = min(normal_rounded, empirical_min)
high_check = max(normal_rounded, empirical_min)
if low_check == high_check:
    check_minutes = [max(1, low_check - 1), low_check, low_check + 1]
else:
    check_minutes = list(range(low_check, high_check + 1))

step_rows = stats_formulas.calculate_training_minute_checks(training_times, check_minutes)
step_df = pd.DataFrame(
    [
        {
            "Whole-minute promise": f"{row['minute']} minutes",
            "Training orders on time": f"{row['on_time_count']:,} / {row['total']:,}",
            "Training % on time": f"{row['on_time_percentage']:.2f}%",
            f"Reaches {target_on_time_pct:.0f}% target?": (
                "Yes — selected"
                if row["minute"] == empirical_min
                else ("Yes" if row["on_time_percentage"] >= target_on_time_pct - 1e-9 else "No")
            ),
        }
        for row in step_rows
    ]
)
st.dataframe(step_df, hide_index=True)

# ==============================================================================
# SECTION 6 — TEST THE BETTER TIME ON LATER ORDERS (FINAL COMPARISON)
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 6</div>', unsafe_allow_html=True)
st.header("Test the Better Time on Later Orders")
st.markdown(
    f"Now we test **both** promises on the exact same **{normal_val['total_validation']:,} untouched later test orders** "
    "so the comparison is completely fair."
)

# Clear visual side-by-side comparison banners
cmp_left, cmp_right = st.columns(2)
with cmp_left:
    norm_banner_cls = "promise-banner-green" if normal_target_met else "promise-banner-red"
    norm_num_cls = "promise-number-green" if normal_target_met else "promise-number-red"
    norm_status = "Met target on test orders" if normal_target_met else "Missed target on test orders"
    st.markdown(
        f"""
        <div class="{norm_banner_cls}">
            <div class="promise-label">Normal Model Promise</div>
            <div class="{norm_num_cls}">{normal_rounded} minutes</div>
            <div class="promise-label">
                {normal_val['actual_on_time_pct']:.2f}% on time · {normal_val['actual_late_pct']:.2f}% late
                ({normal_val['late_count']:,} late) · {norm_status}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with cmp_right:
    emp_banner_cls = "promise-banner-green" if empirical_target_met else "promise-banner-red"
    emp_num_cls = "promise-number-green" if empirical_target_met else "promise-number-red"
    emp_title = "Actual-Data Promise (Recommended)" if empirical_target_met else "Actual-Data Promise"
    emp_status = "Met target on test orders" if empirical_target_met else "Missed target on test orders"
    st.markdown(
        f"""
        <div class="{emp_banner_cls}">
            <div class="promise-label">{emp_title}</div>
            <div class="{emp_num_cls}">{empirical_min} minutes</div>
            <div class="promise-label">
                {empirical_val['actual_on_time_pct']:.2f}% on time · {empirical_val['actual_late_pct']:.2f}% late
                ({empirical_val['late_count']:,} late) · {emp_status}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# Full comparison table
summary_table = pd.DataFrame(
    [
        {
            "Method": "Normal Distribution (Reverse Z-Score)",
            "Promise": f"{normal_rounded} minutes",
            "Test orders on time": f"{normal_val['actual_on_time_pct']:.2f}%",
            "Test orders late": f"{normal_val['actual_late_pct']:.2f}%",
            "Late order count": f"{normal_val['late_count']:,} / {normal_val['total_validation']:,}",
            f"Met {target_on_time_pct:.0f}% target?": "Yes" if normal_target_met else "No",
        },
        {
            "Method": "Actual Training Data (Empirical)",
            "Promise": f"{empirical_min} minutes",
            "Test orders on time": f"{empirical_val['actual_on_time_pct']:.2f}%",
            "Test orders late": f"{empirical_val['actual_late_pct']:.2f}%",
            "Late order count": f"{empirical_val['late_count']:,} / {empirical_val['total_validation']:,}",
            f"Met {target_on_time_pct:.0f}% target?": "Yes" if empirical_target_met else "No",
        },
    ]
)
st.dataframe(summary_table, hide_index=True)

# Side-by-side validation late-rate comparison bar chart
final_fig = go.Figure()
final_fig.add_trace(
    go.Bar(
        x=[
            f"Normal Model Expected<br>({normal_rounded} min)",
            f"Normal Model Actual<br>({normal_rounded} min)",
            f"Actual-Data Promise<br>({empirical_min} min)",
        ],
        y=[
            float(predicted_late_pct),
            float(normal_val["actual_late_pct"]),
            float(empirical_val["actual_late_pct"]),
        ],
        text=[
            f"{predicted_late_pct:.2f}%",
            f"{normal_val['actual_late_pct']:.2f}%",
            f"{empirical_val['actual_late_pct']:.2f}%",
        ],
        textposition="outside",
        marker_color=[
            PRIMARY,
            GREEN if normal_target_met else RED,
            GREEN if empirical_target_met else RED,
        ],
        width=0.45,
        showlegend=False,
    )
)
final_fig.add_hline(
    y=float(target_late_pct),
    line_dash="dash",
    line_color=AMBER,
    line_width=2.2,
    annotation_text=f"Allowed late limit ({target_late_pct:.0f}%)",
    annotation_position="top right",
)
y_upper_2 = max(predicted_late_pct, normal_val["actual_late_pct"], empirical_val["actual_late_pct"], target_late_pct) * 1.28 + 0.5
final_fig.update_yaxes(range=[0, float(y_upper_2)])

st.plotly_chart(
    style_chart(
        final_fig,
        f"Comparing Late Orders on Later Test Data ({normal_rounded} min vs. {empirical_min} min)",
        "",
        "Late orders (%)",
        height=350,
    )
)

# Clear final conclusion using actual computed values
if empirical_target_met:
    st.success(
        f"**{empirical_min} minutes met the {target_on_time_pct:.0f}% target in our validation sample.** "
        f"On the {empirical_val['total_validation']:,} separate later orders, "
        f"**{empirical_val['actual_on_time_pct']:.2f}%** arrived on time and "
        f"**{empirical_val['actual_late_pct']:.2f}%** ({empirical_val['late_count']:,} orders) were late."
    )
else:
    st.warning(
        f"**{empirical_min} minutes did not quite meet the {target_on_time_pct:.0f}% target in our validation sample.** "
        f"On the {empirical_val['total_validation']:,} separate later orders, "
        f"**{empirical_val['actual_on_time_pct']:.2f}%** arrived on time and "
        f"**{empirical_val['actual_late_pct']:.2f}%** ({empirical_val['late_count']:,} orders) were late "
        f"(allowed late limit: {target_late_pct:.0f}%)."
    )

st.caption("Historical test results do not guarantee future delivery performance.")

# ==============================================================================
# SECTION 7 — LIMITATIONS AND VIVA EXPLANATION
# ==============================================================================
st.divider()
st.markdown('<div class="section-kicker">Step 7</div>', unsafe_allow_html=True)
st.header("Limitations and Viva Explanation")
render_viva_section()
