"""
app.py — App Traffic & Speed Analyzer.
Streamlit dashboard: reads a request log, cleans it (data_loader.py), runs the statistics
(stats_formulas.py), and shows plain-English results. Formulas and viva notes live in METHODOLOGY.md.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import data_loader
import stats_formulas

INDIGO, BLUE, AMBER, GREEN, RED = "#4F46E5", "#2563EB", "#F59E0B", "#10B981", "#EF4444"
UNIT_WORD = {
    "1 hour": ("hour", "hr", "hours"),
    "15 min": ("15 min", "15 min", "15-min periods"),
    "5 min": ("5 min", "5 min", "5-min periods"),
}

st.set_page_config(page_title="App Traffic & Speed Analyzer", layout="wide")


def style_plot(fig: go.Figure, title: str, x_label: str, y_label: str, height: int = 360) -> go.Figure:
    """Apply clean white background, generous top margin for single-line legend, and soft gridlines."""
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", y=0.95, yanchor="top"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=55, r=25, t=95, b=55),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    fig.update_xaxes(title_text=x_label, showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(title_text=y_label, showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


# --- SIDEBAR (only the basic controls visible; technical settings in a collapsed expander) ---
data_loader.ensure_sample_csv("sample_data.csv", seed=stats_formulas.RANDOM_SEED)
with st.sidebar:
    # 1. Upload your data
    src = st.radio("Upload your data", ["Use sample data", "Upload my own CSV"])
    use_sample = src == "Use sample data"
    if use_sample:
        raw_df = pd.read_csv("sample_data.csv")
    else:
        up = st.file_uploader("Choose a comma-separated CSV file", type=["csv"])
        if up is None:
            st.info("Upload a comma-separated CSV file to begin.")
            st.stop()
        try:
            raw_df = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()

    cols = list(raw_df.columns)
    if not cols:
        st.error("The uploaded CSV has no columns.")
        st.stop()
    t_idx = cols.index("timestamp") if "timestamp" in cols else 0
    d_idx = cols.index("response_time_ms") if "response_time_ms" in cols else min(1, len(cols) - 1)

    # 2. Select columns
    time_col = st.selectbox("Time column", cols, index=t_idx)
    delay_col = st.selectbox("Speed / delay column", cols, index=d_idx)

    # 3. Speed limit goal (SLA)
    sla_ms = float(
        st.number_input(
            "Speed limit goal (ms)",
            min_value=1.0,
            value=1000.0,
            step=50.0,
            help="How slow is too slow? Example: 1000 ms = 1 second.",
        )
    )

    # Hidden advanced controls
    with st.expander("Advanced settings", expanded=False):
        unit_label = st.selectbox("Input delay unit", ["ms (×1)", "seconds (×1,000)", "minutes (×60,000)"])
        window_size = st.selectbox("Time window", ["5 min", "15 min", "1 hour"], index=2)
        min_req = int(st.slider("Min requests per window (regression)", 1, 30, 5))
        target_pct = float(st.slider("Target % of fast requests", 80, 99, 95))
        selected_n = int(st.select_slider("CLT sample size (n)", options=[5, 15, 30, 50, 100], value=30))
        conf_str = st.selectbox("Confidence level", ["90%", "95%", "99%"], index=1)
        conf_level = int(conf_str[:-1]) / 100.0
        reg_choice = st.radio("Regression target", [f"Window p{target_pct:.0f}% delay", "Window mean delay"])

singular_unit, short_unit, plural_unit = UNIT_WORD[window_size]

# --- DATA CLEANING & STATISTICAL CALCULATIONS ---
events_df, audit = data_loader.clean_events(raw_df, time_col, delay_col, unit_label)
if events_df.empty:
    st.error("No valid rows remained after removing blank, invalid, or negative entries. Check your selected columns.")
    st.stop()

all_win, reg_win = data_loader.make_windows(events_df, window_size, min_req, sla_ms, target_pct)
delays = events_df["delay_ms"].to_numpy()
summary = stats_formulas.descriptive_and_sla_summary(delays, sla_ms, target_pct)
pois = stats_formulas.poisson_check(all_win["request_count"].to_numpy())
ci = stats_formulas.t_confidence_interval(delays, conf_level)

y_col = "target_pct_delay_ms" if reg_choice.startswith("Window p") else "mean_delay_ms"
reg = stats_formulas.simple_linear_regression(
    reg_win["request_count"].to_numpy(), reg_win[y_col].to_numpy(), sla_ms, conf_level
)

total_reqs = summary["n"]
mean_delay = summary["mean"]
target_p_delay = summary["target_delay"]
breach_count = summary["breach_count"]
compliance_pct = summary["compliance_pct"]
w_windows = pois["w"]
lambda_hat = pois["lambda_hat"]
variance = pois["variance"]
max_count = int(all_win["request_count"].max()) if not all_win.empty else 0

# --- HEADER & ABOUT ---
st.title("App Traffic & Speed Analyzer")
subtitle = "Find out how much traffic your app can handle before it becomes too slow."
if use_sample:
    subtitle += " · Showing sample data. Upload your own CSV in the sidebar."
st.caption(subtitle)

with st.expander("About this tool", expanded=False):
    st.markdown(
        "**What it does:** Reads a log of requests (when each request arrived and how long the server took to reply) "
        "and tells you whether your app meets its speed goal, how bursty the traffic is, and at what traffic level "
        "the app starts getting too slow.\n\n"
        "**How to use it:**\n"
        "1. Upload a CSV in the sidebar, or keep the sample data.\n"
        "2. Pick the time column and the delay column.\n"
        "3. Set your speed limit goal in milliseconds.\n"
        "4. Read the four cards at the top, then open the three tabs for details.\n\n"
        "**Data format:** comma-separated CSV, one row per request, for example:"
    )
    st.code("timestamp,response_time_ms\n2026-03-02 09:15:22,412.5\n2026-03-02 09:15:40,1388.0", language="text")
    st.caption(
        "Delays in seconds or minutes can be converted under Advanced settings. Bad rows are removed, never filled "
        "with guesses. Results only describe the traffic range seen in your data; the tool does not predict beyond it."
    )

if audit["low_row_warning"]:
    st.warning(f"Only {audit['valid_rows']:,} valid rows were found (< 50). Treat estimates carefully on small logs.")

# --- TOP 4 PLAIN-ENGLISH CARDS (Bordered containers: no arrows, no truncation) ---
if not reg["is_valid"]:
    danger_val, danger_sub = "Not enough data", "Need more busy periods"
elif reg["trend_already_above"]:
    danger_val, danger_sub = "Over limit always", f"Even quiet {plural_unit} exceed limit"
elif reg["trend_cross_x"] is not None:
    danger_val = f"{round(reg['trend_cross_x']):,} req/{short_unit}"
    if reg["pi_cross_x"] is not None:
        danger_sub = f"Early warning starts at {round(reg['pi_cross_x']):,} req/{short_unit}"
    else:
        danger_sub = "Early warning from lowest load"
elif reg["pi_already_above"] or reg["pi_cross_x"] is not None:
    danger_val = "Watch peak bursts"
    if reg["pi_cross_x"] is not None:
        danger_sub = f"Early warning starts at {round(reg['pi_cross_x']):,} req/{short_unit}"
    else:
        danger_sub = "Individual bursts may exceed limit"
else:
    danger_val = "Safe in this range"
    danger_sub = f"Tested up to {round(reg['x_max']):,} req/{short_unit}"

goal_sub = (
    f"Target: {target_pct:.0f}% — Target met"
    if compliance_pct >= target_pct - 1e-9
    else f"Target: {target_pct:.0f}% — Needs attention"
)

top_cards = [
    ("Total requests analyzed", f"{total_reqs:,}", f"Across {w_windows:,} {plural_unit}"),
    ("Requests meeting speed goal", f"{compliance_pct:.2f}%", goal_sub),
    (f"Slowest {100 - target_pct:.0f}% of requests", f"{target_p_delay:,.1f} ms", f"Limit: {sla_ms:,.0f} ms"),
    ("Danger traffic limit", danger_val, danger_sub),
]
c1, c2, c3, c4 = st.columns(4)
for col, (lbl, big_val, sub_txt) in zip((c1, c2, c3, c4), top_cards):
    with col:
        with st.container(border=True):
            st.caption(lbl)
            st.markdown(f"### {big_val}")
            st.caption(sub_txt)

with st.expander("See raw data & removed bad rows", expanded=False):
    st.caption(
        f"Kept {audit['valid_rows']:,} valid rows out of {audit['raw_rows']:,} total rows "
        f"(removed {audit['blank_rows']:,} blank, {audit['invalid_timestamp_rows']:,} invalid timestamps, "
        f"{audit['non_numeric_rows']:,} non-numeric delays, and {audit['negative_delay_rows']:,} negative delays; "
        f"missing values are never filled with averages)."
    )
    p_raw, p_clean = st.columns(2)
    p_raw.markdown("**Raw CSV (first 5 rows)**")
    p_raw.dataframe(raw_df.head(5), width="stretch", hide_index=True)
    p_clean.markdown("**Cleaned data in ms (first 5 rows)**")
    p_clean.dataframe(events_df.head(5), width="stretch", hide_index=True)

# --- 3 TABS: each starts with a plain-English verdict, then charts with a short note on how to read them ---
tab1, tab2, tab3 = st.tabs([
    "1. Traffic spikes",
    "2. Average speed reliability",
    "3. When traffic breaks the app",
])

# --- TAB 1: TRAFFIC SPIKES ---
with tab1:
    if variance > 1.2 * lambda_hat:
        st.warning(
            f"Traffic is NOT steady. Requests arrive in heavy bursts (up to {max_count:,}/{short_unit}) "
            f"rather than a smooth average of {round(lambda_hat):,}/{short_unit}."
        )
    else:
        st.success(
            f"Traffic looks fairly steady around {round(lambda_hat):,}/{short_unit} "
            f"(peak: {max_count:,}/{short_unit})."
        )

    t1_left, t1_right = st.columns([1.0, 1.55])
    with t1_left:
        st.markdown("**Speed & goal summary**")
        t1_df = pd.DataFrame([
            ("Average speed", f"{mean_delay:,.1f} ms"),
            ("Middle speed (median)", f"{summary['median']:,.1f} ms"),
            ("Typical spread (std dev)", f"{summary['std_dev']:,.1f} ms"),
            (f"Slowest {100 - target_pct:.0f}% speed", f"{target_p_delay:,.1f} ms"),
            ("Too-slow requests", f"{breach_count:,} of {total_reqs:,} (> {sla_ms:,.0f} ms)"),
            ("Requests meeting goal", f"{compliance_pct:.2f}% (target: {target_pct:.0f}%)"),
        ], columns=["Measure", "Result"])
        st.dataframe(t1_df, width="stretch", hide_index=True)
        st.caption(
            f"Pass rate = requests at or under {sla_ms:,.0f} ms ÷ all requests "
            f"({total_reqs - breach_count:,} ÷ {total_reqs:,}). Traffic averages include "
            f"{pois['zero_windows']:,} quiet {plural_unit} with 0 requests, so they are never overstated."
        )

    with t1_right:
        ts_fig = go.Figure()
        for passed, lbl, col_hex in [(True, "Met limit", GREEN), (False, "Missed limit", RED)]:
            sub = all_win[all_win["sla_passed"] == passed]
            ts_fig.add_trace(go.Bar(x=sub["window_start"], y=sub["request_count"], name=lbl, marker_color=col_hex))
        st.plotly_chart(
            style_plot(
                ts_fig,
                f"Requests per {singular_unit} (green = met speed limit, red = missed)",
                "Time",
                f"Requests per {singular_unit}",
                height=330,
            ),
            width="stretch",
        )

    p_fig = go.Figure()
    p_fig.add_trace(go.Bar(x=pois["labels"], y=pois["observed"], name="Actual traffic", marker_color=INDIGO))
    p_fig.add_trace(
        go.Scatter(
            x=pois["labels"],
            y=pois["expected"],
            mode="lines+markers",
            name=f"Steady Poisson flow (λ = {lambda_hat:.1f})",
            line=dict(color=AMBER, width=3),
        )
    )
    st.plotly_chart(
        style_plot(
            p_fig,
            "Actual traffic vs. steady random traffic (Poisson)",
            f"Requests in one {singular_unit}",
            f"Number of {plural_unit}",
            height=350,
        ),
        width="stretch",
    )

    st.caption(
        f"How to read this: the amber line shows how traffic would look if requests arrived at a steady random rate "
        f"(Poisson distribution, average λ = {lambda_hat:.1f} per {singular_unit}). Your traffic varies by "
        f"{variance:,.1f} (variance); for steady traffic this would be close to λ. Bars spreading much wider than the line mean bursts."
    )

# --- TAB 2: AVERAGE SPEED RELIABILITY ---
with tab2:
    if mean_delay <= sla_ms and target_p_delay > sla_ms:
        st.warning(
            f"Average speed is {mean_delay:,.0f} ms (safe), even though rare spikes push the slowest "
            f"{100 - target_pct:.0f}% over the {sla_ms:,.0f} ms limit."
        )
    elif mean_delay <= sla_ms and target_p_delay <= sla_ms:
        st.success(
            f"Average speed is {mean_delay:,.0f} ms and even the slowest {100 - target_pct:.0f}% "
            f"({target_p_delay:,.0f} ms) stays under your {sla_ms:,.0f} ms limit."
        )
    else:
        st.error(f"Even the average speed ({mean_delay:,.0f} ms) is slower than your {sla_ms:,.0f} ms goal.")

    h_fig = go.Figure(go.Histogram(x=delays, nbinsx=60, name="Individual requests", marker_color=BLUE, opacity=0.82))
    # Sort markers left-to-right and stagger y-heights so close vertical lines never overlap
    raw_markers = sorted(
        [
            (summary["median"], f"Median ({summary['median']:,.0f} ms)", GREEN, "dot"),
            (mean_delay, f"Mean ({mean_delay:,.0f} ms)", INDIGO, "dash"),
            (target_p_delay, f"Slowest {100 - target_pct:.0f}% ({target_p_delay:,.0f} ms)", AMBER, "solid"),
            (sla_ms, f"Speed limit ({sla_ms:,.0f} ms)", RED, "dashdot"),
        ],
        key=lambda item: item[0],
    )
    for (x_val, label_txt, col_hex, dash_style), y_pos in zip(raw_markers, [0.96, 0.78, 0.60, 0.42]):
        h_fig.add_vline(x=x_val, line_dash=dash_style, line_width=2.2, line_color=col_hex)
        h_fig.add_annotation(
            x=x_val,
            y=y_pos,
            yref="paper",
            xanchor="left",
            xshift=5,
            text=label_txt,
            showarrow=False,
            font=dict(color=col_hex, size=11.5),
            bgcolor="rgba(255,255,255,0.90)",
        )
    st.plotly_chart(
        style_plot(h_fig, "How fast are individual requests?", "Request delay (ms)", "Number of requests", height=360),
        width="stretch",
    )
    st.caption(
        f"How to read this: each bar counts requests in a delay range. A long tail to the right means a few very slow "
        f"requests, which is why the slowest {100 - target_pct:.0f}% is a better speed check than the average."
    )

    st.caption(
        "Next: can we trust the average? We repeatedly pick random groups of requests and average each group "
        "(Central Limit Theorem). Bigger groups give narrower, more bell-shaped results."
    )

    panel_ns = [5, selected_n if selected_n in (15, 30, 50) else 30, 100]
    sims = [stats_formulas.clt_simulation(delays, k_val, 1000) for k_val in panel_ns]
    titles = [f"Average of {s['n']} requests" + (" (selected)" if s["n"] == selected_n else "") for s in sims]

    clt_fig = make_subplots(rows=1, cols=3, subplot_titles=titles, shared_xaxes=True)
    for idx, (s, col_hex) in enumerate(zip(sims, [AMBER, INDIGO, GREEN]), start=1):
        clt_fig.add_trace(go.Histogram(x=s["sample_means"], nbinsx=30, name=titles[idx - 1], marker_color=col_hex), row=1, col=idx)
        clt_fig.update_xaxes(title_text="Average delay (ms)", row=1, col=idx, showgrid=False, linecolor="#E2E8F0")
        clt_fig.update_yaxes(title_text="Sample groups (of 1,000)" if idx == 1 else "", row=1, col=idx, gridcolor="#E2E8F0")
    clt_fig.update_layout(
        title=dict(text="Why averages become reliable as you collect more requests (CLT)", x=0.0, xanchor="left", y=0.95, yanchor="top"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=330,
        margin=dict(l=55, r=25, t=85, b=55),
        showlegend=False,
    )
    st.plotly_chart(clt_fig, width="stretch")

    se_df = pd.DataFrame(
        [
            (titles[i], f"{s['mean_of_means']:,.1f} ms", f"{s['empirical_se']:,.1f} ms", f"{s['theoretical_se']:,.1f} ms")
            for i, s in enumerate(sims)
        ],
        columns=["Sample group size", "Average across 1,000 groups", "Simulated wobble (SE)", "Formula wobble (s / √n)"],
    )
    st.dataframe(se_df, width="stretch", hide_index=True)
    sel_sim = sims[panel_ns.index(selected_n)]
    st.caption(
        f"Wobble shrinks as groups grow (standard error = spread ÷ √n). For groups of {selected_n}, the formula predicts "
        f"{sel_sim['theoretical_se']:.1f} ms and the simulation measured {sel_sim['empirical_se']:.1f} ms."
    )

    ci_fig = go.Figure(
        go.Scatter(
            x=[ci["mean"]],
            y=["True average range"],
            mode="markers",
            marker=dict(size=12, color=INDIGO),
            error_x=dict(type="data", array=[ci["margin_of_error"]], visible=True, color=INDIGO, thickness=3, width=9),
            name=f"{ci['low']:,.1f} to {ci['high']:,.1f} ms",
        )
    )
    ci_fig.add_vline(x=sla_ms, line_dash="dashdot", line_width=2.2, line_color=RED)
    ci_fig.add_annotation(
        x=sla_ms, y=0.88, yref="paper", xanchor="left", xshift=5,
        text=f"Speed limit ({sla_ms:,.0f} ms)", showarrow=False, font=dict(color=RED, size=11.5), bgcolor="rgba(255,255,255,0.9)",
    )
    st.plotly_chart(
        style_plot(ci_fig, f"{int(conf_level * 100)}% confident range for the true average speed", "Delay (ms)", "", height=250),
        width="stretch",
    )

    st.caption(
        f"Based on all {ci['n']:,} requests, the true average delay is between {ci['low']:,.1f} ms and "
        f"{ci['high']:,.1f} ms with {int(conf_level * 100)}% confidence (Student's t interval, used because the "
        f"true spread of all possible requests is unknown)."
    )

# --- TAB 3: WHEN TRAFFIC BREAKS THE APP ---
with tab3:
    if not reg["is_valid"]:
        st.info("Not enough busy periods to draw a reliable traffic-vs-speed line yet.")
    else:
        b0, b1, r_squared, s_res = reg["b0"], reg["b1"], reg["r_squared"], reg["s"]
        x_min, x_max, m_wins = reg["x_min"], reg["x_max"], reg["m"]

        if reg["trend_already_above"]:
            st.error(f"Even quiet {plural_unit} are already slower than {sla_ms:,.0f} ms. Speed up the app or add capacity now.")
        elif b1 <= 0:
            st.info(f"In this dataset, higher traffic did not increase delay (R² = {r_squared * 100:.0f}%). Look at the chart to check for other causes.")
        elif reg["trend_cross_x"] is not None:
            strength_word = "strongly " if r_squared >= 0.5 else ""
            st.error(
                f"More traffic {strength_word}increases delay (R² = {r_squared * 100:.0f}%). "
                f"Add server capacity before traffic hits {round(reg['trend_cross_x']):,} requests/{singular_unit}."
            )
        elif reg["pi_cross_x"] is not None or reg["pi_already_above"]:
            st.warning(
                f"Average delay stays below {sla_ms:,.0f} ms, but individual busy {plural_unit} "
                f"can spike past the limit inside the shaded band (R² = {r_squared * 100:.0f}%)."
            )
        else:
            st.success(
                f"Delay stays safely under {sla_ms:,.0f} ms across the entire tested range "
                f"({round(x_min):,}–{round(x_max):,} req/{singular_unit}, R² = {r_squared * 100:.0f}%)."
            )

        slope_text = f"+{b1:.2f} ms" if b1 >= 0 else f"{b1:.2f} ms"
        model_cards = [
            ("Extra delay per +1 request", slope_text),
            ("Base delay (intercept)", f"{b0:,.0f} ms"),
            ("Traffic explains delay (R²)", f"{r_squared * 100:.0f}%"),
            ("Typical error (±)", f"±{s_res:,.0f} ms"),
        ]
        m1, m2, m3, m4 = st.columns(4)
        for col, (m_lbl, m_val) in zip((m1, m2, m3, m4), model_cards):
            with col:
                with st.container(border=True):
                    st.caption(m_lbl)
                    st.markdown(f"#### {m_val}")
        st.caption(
            f"Correlation r = {reg['r']:.3f} · Tested range: {round(x_min):,}–{round(x_max):,} req/{short_unit} "
            f"across {m_wins:,} {plural_unit} (periods with at least {min_req} requests)."
        )

        r_fig = go.Figure()
        r_fig.add_trace(
            go.Scatter(
                x=np.concatenate([reg["x_grid"], reg["x_grid"][::-1]]),
                y=np.concatenate([reg["pi_high"], reg["pi_low"][::-1]]),
                fill="toself",
                fillcolor="rgba(245,158,11,0.15)",
                line=dict(color="rgba(245,158,11,0.35)"),
                name="Warning zone (PI)",
            )
        )
        r_fig.add_trace(go.Scatter(x=reg["x_grid"], y=reg["ci_high"], mode="lines", line=dict(color=BLUE, dash="dash", width=1.4), name="Mean range"))
        r_fig.add_trace(go.Scatter(x=reg["x_grid"], y=reg["ci_low"], mode="lines", line=dict(color=BLUE, dash="dash", width=1.4), showlegend=False))
        for passed, lbl, col_hex in [(True, "Safe", GREEN), (False, "Too slow", RED)]:
            sub = reg_win[reg_win["sla_passed"] == passed]
            if not sub.empty:
                r_fig.add_trace(go.Scatter(x=sub["request_count"], y=sub[y_col], mode="markers", name=lbl, marker=dict(size=8, color=col_hex)))
        r_fig.add_trace(go.Scatter(x=reg["x_grid"], y=reg["y_grid_hat"], mode="lines", name="Trend line", line=dict(color=INDIGO, width=3)))
        r_fig.add_hline(y=sla_ms, line_color=RED, line_width=2, annotation_text=f"Speed limit ({sla_ms:,.0f} ms)", annotation_position="top left")

        if reg["pi_cross_x"] is not None:
            r_fig.add_vline(x=reg["pi_cross_x"], line_dash="dot", line_color=AMBER, line_width=2)
            r_fig.add_annotation(
                x=reg["pi_cross_x"], y=0.10, yref="paper", xanchor="left", xshift=5,
                text=f"Early warning ({round(reg['pi_cross_x']):,} req/{short_unit})",
                showarrow=False, font=dict(color="#B45309", size=11.5), bgcolor="rgba(255,255,255,0.9)",
            )
        if reg["trend_cross_x"] is not None:
            r_fig.add_vline(x=reg["trend_cross_x"], line_dash="dot", line_color=RED, line_width=2)
            r_fig.add_annotation(
                x=reg["trend_cross_x"], y=0.90, yref="paper", xanchor="left", xshift=5,
                text=f"Danger limit ({round(reg['trend_cross_x']):,} req/{short_unit})",
                showarrow=False, font=dict(color=RED, size=11.5), bgcolor="rgba(255,255,255,0.9)",
            )
        st.plotly_chart(
            style_plot(
                r_fig,
                f"Traffic vs. speed ({m_wins:,} {plural_unit} tested — no guessing past observed peak)",
                f"Requests per {singular_unit}",
                "Delay (ms)",
                height=430,
            ),
            width="stretch",
        )
        sign_word = "+" if b1 >= 0 else "−"
        st.caption(
            f"How to read this: the solid line is the best straight-line fit (linear regression): delay ≈ {b0:,.0f} "
            f"{sign_word} {abs(b1):.1f} × requests. Dashed lines show where the average delay likely sits; the shaded band "
            f"shows where a single busy {singular_unit} could land (prediction interval). Lines stop at the busiest "
            f"{singular_unit} in your data, so the tool never guesses beyond it."
        )

        res_fig = go.Figure(go.Scatter(x=reg["y_hat"], y=reg["residuals"], mode="markers", name="Prediction error", marker=dict(color=INDIGO, size=8)))
        res_fig.add_hline(y=0.0, line_dash="dash", line_color="#0F172A")
        st.plotly_chart(
            style_plot(
                res_fig,
                "Prediction error check (dots should scatter evenly around 0)",
                "Predicted delay (ms)",
                "Error (actual − predicted ms)",
                height=280,
            ),
            width="stretch",
        )
        st.caption(
            "If dots curve sharply upward or fan out wider on the right, real delays grow faster than a straight line. "
            "Correlation does not prove causation."
        )

st.divider()
with st.expander("How this is calculated", expanded=False):
    st.markdown(
        "- **Pass rate:** requests at or under your speed limit ÷ all requests.\n"
        f"- **Slowest {100 - target_pct:.0f}%:** the {target_pct:.0f}th percentile of all delays.\n"
        f"- **Traffic bursts:** requests are counted per {singular_unit} (including empty ones) and compared with a "
        "Poisson distribution, the pattern of steady random arrivals.\n"
        "- **Reliable average:** 1,000 random groups of requests are averaged to show how the average settles "
        "(Central Limit Theorem); the range for the true average uses a Student's t confidence interval.\n"
        f"- **Danger traffic limit:** a straight line is fitted to delay vs. requests per {singular_unit} "
        f"(linear regression, using {plural_unit} with at least {min_req} requests). The danger limit is where that "
        "line crosses your speed limit; the early warning is where the prediction band crosses it. Nothing is "
        "predicted beyond the busiest period in your data.\n"
        f"- **Repeatable results:** random steps use a fixed seed ({stats_formulas.RANDOM_SEED}), so the same data "
        "always gives the same answer."
    )
    st.caption("Full formulas and step-by-step explanations are in METHODOLOGY.md in the project folder.")
