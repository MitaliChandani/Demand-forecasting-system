import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import time
import io

from data.data_generator import generate_retail_dataset
from utils.preprocessor import DataPreprocessor
from utils.evaluator import compare_models
from utils.visualizations import (
    plot_historical_demand, plot_forecast, plot_multi_model_forecast,
    plot_model_comparison_bar, plot_decomposition, plot_scenario_simulation,
    plot_feature_importance, plot_outlier_analysis, MODEL_COLORS,
)
from models.forecast_engine import ForecastEngine
from models.models import get_available_models

st.set_page_config(
    page_title="DemandIQ — Retail Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

:root {
    --bg:
    --surface:
    --card:
    --border:
    --accent:
    --accent2:
    --green:
    --text:
    --muted:
    --mono:    'IBM Plex Mono', monospace;
    --sans:    'IBM Plex Sans', sans-serif;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,
    border-right: 1px solid var(--border);
}

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 12px !important;
}
[data-testid="metric-container"] label {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    font-family: var(--mono) !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: var(--mono) !important;
    font-size: 1.6rem !important;
    font-weight: 600 !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: white !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s ease;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Select/slider */
.stSelectbox > div, .stMultiSelect > div {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
}
.stSlider > div { padding: 0.25rem 0; }

/* Dataframe */
.stDataFrame { border-radius: 8px !important; overflow: hidden; }

/* Headers */
h1 { font-family: var(--mono) !important; font-weight: 600 !important;
     background: linear-gradient(90deg,
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
h2, h3 { font-family: var(--mono) !important; color:

/* Divider */
hr { border-color: var(--border) !important; margin: 1rem 0; }

/* Status boxes */
.info-box {
    background: rgba(37, 99, 235, 0.08);
    border-left: 3px solid var(--accent);
    border-radius: 4px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-family: var(--mono);
    font-size: 0.82rem;
    color:
}
.success-box {
    background: rgba(16, 185, 129, 0.08);
    border-left: 3px solid var(--green);
    border-radius: 4px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-family: var(--mono);
    font-size: 0.82rem;
    color:
}

/* Logo area */
.logo-text {
    font-family: var(--mono);
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.logo-sub {
    font-family: var(--sans);
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.12em;
}

/* Model badge */
.model-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-family: var(--mono);
    font-size: 0.7rem;
    font-weight: 600;
    background: rgba(37,99,235,0.15);
    color:
    border: 1px solid rgba(37,99,235,0.3);
    margin: 2px;
}

/* Section header */
.section-header {
    font-family: var(--mono);
    font-size: 0.7rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    padding: 4px 0;
    border-bottom: 1px solid var(--border);
    margin: 1rem 0 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

def init_state():
    defaults = {
        "raw_df":        None,
        "engine":        None,
        "results":       {},
        "series":        None,
        "comparison_df": None,
        "fitted":        False,
        "product_id":    None,
        "store_id":      None,
        "model_name":    "Random Forest",
        "horizon":       30,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

@st.cache_data(show_spinner=False)
def load_sample_data() -> pd.DataFrame:
    """Generate and cache the synthetic dataset."""
    return generate_retail_dataset(n_products=5, n_stores=3)

def load_user_data(uploaded_file) -> pd.DataFrame:
    """Parse user-uploaded CSV."""
    return pd.read_csv(uploaded_file, parse_dates=["Date"])

def get_preprocessor() -> DataPreprocessor:
    return DataPreprocessor()

def format_metric(val: float, fmt: str = ".2f") -> str:
    if pd.isna(val):
        return "N/A"
    return f"{val:{fmt}}"

with st.sidebar:
    st.markdown("""
    <div style="padding: 1rem 0 0.5rem 0; text-align:center;">
        <div class="logo-text">⚡ DemandIQ</div>
        <div class="logo-sub">Retail Demand Intelligence</div>
    </div>
    <hr/>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">01 / Data Source</div>', unsafe_allow_html=True)
    data_source = st.radio("", ["Use Sample Data", "Upload CSV"], horizontal=True, label_visibility="collapsed")

    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        if uploaded:
            try:
                st.session_state["raw_df"] = load_user_data(uploaded)
                st.markdown('<div class="success-box">✓ File loaded successfully</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Failed to load: {e}")
        else:
            st.markdown('<div class="info-box">ℹ Awaiting CSV upload</div>', unsafe_allow_html=True)
    else:
        with st.spinner("Loading sample data…"):
            st.session_state["raw_df"] = load_sample_data()
        st.markdown('<div class="success-box">✓ Sample data loaded (5 products × 3 stores × 3 years)</div>', unsafe_allow_html=True)

    df = st.session_state["raw_df"]
    if df is not None:
        st.markdown('<div class="section-header">02 / Filter</div>', unsafe_allow_html=True)
        products = sorted(df["Product_ID"].unique().tolist())
        stores   = sorted(df["Store_ID"].unique().tolist())

        product_id = st.selectbox("Product", products)
        store_id   = st.selectbox("Store", stores)
        st.session_state["product_id"] = product_id
        st.session_state["store_id"]   = store_id

    available_models = {k: v for k, v in get_available_models().items() if v}
    st.markdown('<div class="section-header">03 / Model & Horizon</div>', unsafe_allow_html=True)

    model_name = st.selectbox("Forecast Model", list(available_models.keys()), index=3)
    st.session_state["model_name"] = model_name

    horizon = st.select_slider(
        "Forecast Horizon",
        options=[7, 14, 30, 60, 90],
        value=30,
        format_func=lambda x: f"{x} days",
    )
    st.session_state["horizon"] = horizon

    st.markdown('<div class="section-header">04 / Compare Models</div>', unsafe_allow_html=True)
    compare_models_list = st.multiselect(
        "Select models to compare",
        options=list(available_models.keys()),
        default=list(available_models.keys())[:3],
    )

    st.markdown("<br/>", unsafe_allow_html=True)
    run_btn = st.button("🚀  RUN FORECAST", use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-header">About</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.72rem; color:#64748B; font-family:'IBM Plex Mono', monospace; line-height:1.8;">
    B.Tech Major Project<br/>
    Demand Forecasting System<br/>
    <br/>
    Models: MA · ETS · SARIMA<br/>
    RF · XGBoost · LightGBM<br/>
    Prophet<br/>
    </div>
    """, unsafe_allow_html=True)

st.markdown("# ⚡ DemandIQ — Retail Demand Forecasting")

if df is None:
    st.info("👈 Load data from the sidebar to get started.")
    st.stop()

prep = get_preprocessor()
series_df = prep.get_series_for_product_store(df, product_id, store_id)
series = series_df.set_index("Date")["Sales"]
st.session_state["series"] = series

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Records", f"{len(series_df):,}")
col2.metric("Avg Daily Sales", f"{series.mean():.1f}")
col3.metric("Peak Sales",      f"{series.max():.1f}")
col4.metric("Date Range",      f"{series.index.min().strftime('%Y-%m')} – {series.index.max().strftime('%Y-%m')}")
col5.metric("Forecast Horizon", f"{st.session_state['horizon']}d")

st.markdown("---")

if run_btn:
    with st.spinner("🔄 Fitting models and generating forecasts…"):
        start = time.time()

        try:
            engine = ForecastEngine(test_size=30)
            engine.prepare_data(series_df)

            engine.fit_model(model_name)
            primary_result = engine.predict_model(model_name, horizon)

            comp_results = {model_name: primary_result}
            for m in compare_models_list:
                if m != model_name:
                    try:
                        engine.fit_model(m)
                        comp_results[m] = engine.predict_model(m, horizon)
                    except Exception as e:
                        st.warning(f"⚠️ {m} failed: {e}")

            results_with_metrics = [r for r in comp_results.values() if r.metrics]
            comp_df = compare_models(results_with_metrics) if results_with_metrics else pd.DataFrame()

            elapsed = time.time() - start

            st.session_state.update({
                "engine":        engine,
                "results":       comp_results,
                "comparison_df": comp_df,
                "fitted":        True,
            })

            st.success(f"✅ Forecasts generated in {elapsed:.1f}s — {len(comp_results)} models trained")

        except Exception as e:
            st.error(f"❌ Forecasting error: {e}")
            import traceback; st.code(traceback.format_exc())

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Historical",
    "🔮 Forecast",
    "📉 Model Comparison",
    "🔬 Decomposition",
    "⚠️ Outliers",
    "🎛 Scenario Sim",
])

with tab1:
    st.markdown("### Historical Demand")
    st.markdown(f"*Showing data for **{product_id}** @ **{store_id}***")

    outlier_mask = prep.detect_outliers(series_df)
    outlier_series_mask = outlier_mask.reindex(series.index, fill_value=False)

    fig_hist = plot_historical_demand(
        series, outlier_series_mask,
        title=f"Daily Sales — {product_id} / {store_id}",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Descriptive Statistics**")
        st.dataframe(series.describe().to_frame("Sales").round(2), use_container_width=True)
    with c2:
        st.markdown("**Monthly Aggregation**")
        monthly = series.resample("ME").sum().reset_index()
        monthly.columns = ["Month", "Total Sales"]
        monthly["Month"] = monthly["Month"].dt.strftime("%Y-%m")
        st.dataframe(monthly.tail(12), use_container_width=True, height=280)
    with c3:
        st.markdown("**Promo vs Non-Promo**")
        promo_df = series_df.groupby("Promotion")["Sales"].agg(["mean", "sum"]).round(2)
        promo_df.index = ["No Promo", "Promo"]
        promo_df.columns = ["Avg Sales", "Total Sales"]
        st.dataframe(promo_df, use_container_width=True)

        holiday_df = series_df.groupby("Holiday")["Sales"].mean().round(2).to_frame()
        holiday_df.index = ["Non-Holiday", "Holiday"]
        holiday_df.columns = ["Avg Sales"]
        st.markdown("**Holiday vs Non-Holiday**")
        st.dataframe(holiday_df, use_container_width=True)

with tab2:
    if not st.session_state["fitted"]:
        st.info("👈 Click **RUN FORECAST** in the sidebar to generate predictions.")
    else:
        results  = st.session_state["results"]
        engine   = st.session_state["engine"]
        primary  = results.get(model_name)

        if primary:
            st.markdown(f"### Forecast — {model_name}")
            st.markdown(f"*{horizon}-day ahead forecast for **{product_id}** @ **{store_id}***")

            fig_fc = plot_forecast(series, primary, f"{model_name} — {horizon}-Day Forecast")
            st.plotly_chart(fig_fc, use_container_width=True)

            if primary.metrics:
                m = primary.metrics
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("MAE",   format_metric(m.get("MAE", float("nan"))))
                mc2.metric("RMSE",  format_metric(m.get("RMSE", float("nan"))))
                mc3.metric("MAPE",  format_metric(m.get("MAPE", float("nan")), ".1f") + "%")
                mc4.metric("R²",    format_metric(m.get("R²", float("nan"))))

            fc_df = primary.forecast_df
            st.markdown("**Forecast Table**")
            st.dataframe(fc_df.style.format({
                "Forecast": "{:.1f}", "Lower_CI": "{:.1f}", "Upper_CI": "{:.1f}"
            }), use_container_width=True, height=250)

            csv_buffer = io.StringIO()
            fc_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="⬇️  Download Forecast CSV",
                data=csv_buffer.getvalue(),
                file_name=f"forecast_{product_id}_{store_id}_{model_name.replace(' ','_')}_{horizon}d.csv",
                mime="text/csv",
            )

        if model_name in {"Random Forest", "XGBoost", "LightGBM"} and engine:
            fitted_m = engine.fitted_models.get(model_name)
            if fitted_m and engine._X_train is not None:
                st.markdown("### Feature Importance")
                fig_imp = plot_feature_importance(fitted_m, engine._X_train.columns.tolist())
                st.plotly_chart(fig_imp, use_container_width=True)

with tab3:
    if not st.session_state["fitted"]:
        st.info("👈 Run forecasts to see model comparison.")
    else:
        results     = st.session_state["results"]
        comp_df     = st.session_state["comparison_df"]

        st.markdown("### Model Comparison")

        if len(results) > 1:
            fig_multi = plot_multi_model_forecast(series, results)
            st.plotly_chart(fig_multi, use_container_width=True)

        if comp_df is not None and not comp_df.empty:
            metric_options = [c for c in comp_df.columns if c != "Model"]
            sel_metric = st.selectbox("Metric to compare", metric_options, index=1)
            fig_bar = plot_model_comparison_bar(comp_df, sel_metric)
            st.plotly_chart(fig_bar, use_container_width=True)

            st.markdown("**Full Metrics Table**")
            st.dataframe(
                comp_df.style.format({c: "{:.3f}" for c in comp_df.columns if c != "Model"})
                       .highlight_min(subset=[c for c in comp_df.columns if c in {"MAE","RMSE","MAPE","sMAPE","MASE"}], color="#0F3D2E")
                       .highlight_max(subset=[c for c in comp_df.columns if c in {"R²"}], color="#0F3D2E"),
                use_container_width=True,
            )

            comp_csv = io.StringIO()
            comp_df.to_csv(comp_csv, index=False)
            st.download_button(
                "⬇️  Download Comparison CSV",
                data=comp_csv.getvalue(),
                file_name="model_comparison.csv",
                mime="text/csv",
            )

        st.markdown("### Model Selection Rationale")
        st.markdown("""
        | Model | Type | Strengths | Weaknesses |
        |---|---|---|---|
        | Moving Average | Baseline | Simple, interpretable | No trend/seasonality capture |
        | Exp. Smoothing | Statistical | Handles trend & seasonality | Linear assumptions |
        | SARIMA | Statistical | Captures autocorrelation, CI | Slow to fit, stationary assumption |
        | Random Forest | ML | Non-linear, robust to outliers | Needs many features, no extrapolation |
        | XGBoost | ML | Best-in-class accuracy, regularisation | Requires hyperparameter tuning |
        | LightGBM | ML | Fastest, great on large data | Same as XGBoost |
        | Prophet | Meta/FB | Auto-detects seasonality, holidays | Black-box, may overfit |
        """)

with tab4:
    st.markdown("### Trend & Seasonality Decomposition")
    st.markdown("*Additive decomposition: Sales = Trend + Seasonality + Residual*")

    if len(series) < 30:
        st.warning("Need at least 30 days of data for decomposition.")
    else:
        fig_decomp = plot_decomposition(series)
        st.plotly_chart(fig_decomp, use_container_width=True)

        st.markdown("### Autocorrelation Analysis")
        lags = list(range(1, 31))
        acf_vals = [float(series.autocorr(lag=l)) for l in lags]
        import plotly.graph_objects as go
        fig_acf = go.Figure(go.Bar(
            x=lags, y=acf_vals,
            marker_color=["#2563EB" if v > 0 else "#DC2626" for v in acf_vals],
        ))
        fig_acf.update_layout(
            title="Autocorrelation Function (ACF) — up to lag 30",
            xaxis_title="Lag (days)", yaxis_title="Autocorrelation",
            paper_bgcolor="#0F172A", plot_bgcolor="#1E293B",
            font=dict(color="#CBD5E1"), height=320,
            margin=dict(l=40, r=20, t=50, b=40),
        )
        fig_acf.add_hline(y=0, line_color="#475569")
        sig = 1.96 / np.sqrt(len(series))
        fig_acf.add_hline(y=sig,  line_dash="dash", line_color="#F59E0B", opacity=0.6)
        fig_acf.add_hline(y=-sig, line_dash="dash", line_color="#F59E0B", opacity=0.6)
        st.plotly_chart(fig_acf, use_container_width=True)

with tab5:
    st.markdown("### Outlier Detection")

    col_m, col_t = st.columns([1, 3])
    with col_m:
        outlier_method = st.radio("Detection Method", ["IQR", "Z-Score"], horizontal=False)

    outlier_mask = prep.detect_outliers(series_df, method=outlier_method.lower().replace("-", ""))

    with col_t:
        n_out = int(outlier_mask.sum())
        pct_out = n_out / len(outlier_mask) * 100
        st.markdown(f"**{n_out} outliers detected** ({pct_out:.1f}% of data)")

    fig_out = plot_outlier_analysis(series, outlier_mask)
    st.plotly_chart(fig_out, use_container_width=True)

    if n_out > 0:
        st.markdown("**Outlier Records**")
        outlier_records = series_df[outlier_mask.values].copy()
        st.dataframe(outlier_records, use_container_width=True)

with tab6:
    st.markdown("### Scenario Simulation")
    st.markdown("*Change price or promotion and see how demand is projected to change.*")

    if not st.session_state["fitted"]:
        st.info("👈 Run a forecast first before simulating scenarios.")
    else:
        engine = st.session_state["engine"]
        results = st.session_state["results"]

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            avg_price = float(series_df["Price"].mean())
            scen_price = st.slider(
                "Scenario Price",
                min_value=float(avg_price * 0.5),
                max_value=float(avg_price * 1.8),
                value=avg_price,
                step=float(avg_price * 0.05),
                format="$%.2f",
            )
        with sc2:
            scen_promo = st.selectbox("Promotion Active", [0, 1], format_func=lambda x: "Yes" if x else "No")
        with sc3:
            scen_holiday = st.selectbox("Holiday Period", [0, 1], format_func=lambda x: "Yes" if x else "No")

        sim_model = st.selectbox("Model for simulation", list(results.keys()))

        if st.button("▶  Simulate Scenario"):
            with st.spinner("Simulating…"):
                try:
                    baseline = engine.predict_model(sim_model, horizon, scenario=None)

                    scenario = {
                        "price":     scen_price,
                        "promotion": scen_promo,
                        "holiday":   scen_holiday,
                    }
                    scen_result = engine.predict_model(sim_model, horizon, scenario=scenario)

                    fig_sim = plot_scenario_simulation(baseline, scen_result)
                    st.plotly_chart(fig_sim, use_container_width=True)

                    sc_col1, sc_col2 = st.columns(2)
                    with sc_col1:
                        st.metric("Baseline Total Demand", f"{baseline.forecast.sum():.0f} units")
                    with sc_col2:
                        delta = scen_result.forecast.sum() - baseline.forecast.sum()
                        st.metric(
                            "Scenario Total Demand",
                            f"{scen_result.forecast.sum():.0f} units",
                            delta=f"{delta:+.0f} units",
                        )

                except Exception as e:
                    st.error(f"Simulation error: {e}")

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#334155; font-family:'IBM Plex Mono',monospace; font-size:0.7rem; padding:0.5rem;">
    ⚡ DemandIQ — Demand Forecasting System &nbsp;·&nbsp; B.Tech Major Project &nbsp;·&nbsp;
    Built with Python · Streamlit · Scikit-learn · XGBoost · LightGBM · Prophet
</div>
""", unsafe_allow_html=True)
