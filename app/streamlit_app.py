import sys
from pathlib import Path
from datetime import datetime, timedelta
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ui.components import (
    inject_ui,
    style_plotly,
    render_twc_banner,
    render_row_nav,
    render_section_header,
    render_widget_grid,
    render_hourly_accordion,
    render_about_card,
)

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

st.set_page_config(
    page_title="AeroSense AI — Hour-by-Hour Air Quality",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_ui()

INDIA_CITIES = {
    "Howrah": (22.5958, 88.2636),
    "Kolkata": (22.5726, 88.3639),
    "Siliguri": (26.7271, 88.3953),
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867),
    "Pune": (18.5204, 73.8567),
    "Ahmedabad": (23.0225, 72.5714),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Kanpur": (26.4499, 80.3319),
    "Varanasi": (25.3176, 82.9739),
    "Agra": (27.1767, 78.0081),
    "Patna": (25.5941, 85.1376),
    "Guwahati": (26.1445, 91.7362),
    "Bhubaneswar": (20.2961, 85.8245),
    "Ranchi": (23.3441, 85.3096),
    "Raipur": (21.2514, 81.6296),
    "Indore": (22.7196, 75.8577),
    "Bhopal": (23.2599, 77.4126),
    "Nagpur": (21.1458, 79.0882),
    "Surat": (21.1702, 72.8311),
    "Vadodara": (22.3072, 73.1812),
    "Chandigarh": (30.7333, 76.7794),
    "Amritsar": (31.6340, 74.8723),
    "Ludhiana": (30.9010, 75.8573),
    "Dehradun": (30.3165, 78.0322),
    "Srinagar": (34.0837, 74.7973),
    "Visakhapatnam": (17.6868, 83.2185),
    "Coimbatore": (11.0168, 76.9558),
    "Kochi": (9.9312, 76.2673),
    "Thiruvananthapuram": (8.5241, 76.9366),
}


def pm25_to_cpcb_subindex(pm25: float):
    breakpoints = [
        (0, 30, 0, 50, "Good", "#16A34A", "Minimal impact. Normal outdoor activities are fine."),
        (30, 60, 51, 100, "Satisfactory", "#65A30D", "Minor breathing discomfort possible for sensitive groups."),
        (60, 90, 101, 200, "Moderate", "#D97706", "Sensitive individuals should reduce prolonged outdoor exertion."),
        (90, 120, 201, 300, "Poor", "#EA580C", "Consider limiting prolonged outdoor exercise; wear a mask if needed."),
        (120, 250, 301, 400, "Very Poor", "#DC2626", "Avoid strenuous outdoor activity; keep windows closed during peak hours."),
        (250, 500, 401, 500, "Severe", "#7E22CE", "Minimize outdoor exposure and follow official CPCB/local advisories."),
    ]
    val = max(0.0, float(pm25))
    for c_lo, c_hi, i_lo, i_hi, cat, color, tip in breakpoints:
        if val <= c_hi:
            aqi = ((i_hi - i_lo) / (c_hi - c_lo)) * (val - c_lo) + i_lo
            return round(aqi), cat, color, tip
    return 500, "Severe", "#7E22CE", "Minimize outdoor exposure and follow official CPCB/local advisories."


@st.cache_data(ttl=1800)
def fetch_live_city_df(lat: float, lon: float):
    w_res = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon, "past_days": 3, "forecast_days": 1,
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
            "timezone": "Asia/Kolkata",
        },
        timeout=20,
    )
    w_res.raise_for_status()
    w_df = pd.DataFrame(w_res.json()["hourly"]).rename(columns={"time": "timestamp"})

    aq_res = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lat, "longitude": lon, "past_days": 3, "forecast_days": 1,
            "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone",
            "timezone": "Asia/Kolkata",
        },
        timeout=20,
    )
    aq_res.raise_for_status()
    aq_df = pd.DataFrame(aq_res.json()["hourly"]).rename(columns={"time": "timestamp"})

    live = pd.merge(aq_df, w_df, on="timestamp", how="inner")
    live["timestamp"] = pd.to_datetime(live["timestamp"])
    live = live[live["timestamp"] <= pd.Timestamp.now()].sort_values("timestamp").reset_index(drop=True)

    live["hour"] = live["timestamp"].dt.hour
    live["day_of_week"] = live["timestamp"].dt.dayofweek
    live["month"] = live["timestamp"].dt.month
    live["pm25_lag_1h"] = live["pm2_5"].shift(1)
    live["pm25_lag_24h"] = live["pm2_5"].shift(24)
    live["pm25_lag_48h"] = live["pm2_5"].shift(48)
    live["pm25_roll_mean_24h"] = live["pm2_5"].rolling(window=24).mean()
    live["pm25_roll_std_24h"] = live["pm2_5"].rolling(window=24).std()
    return live.dropna()


@st.cache_data(ttl=3600)
def fetch_city_comparison(cities: dict, days: int = 14):
    end_date = (datetime.today() - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=days + 1)).strftime("%Y-%m-%d")
    frames = []
    for city, (lat, lon) in cities.items():
        res = requests.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={
                "latitude": lat, "longitude": lon,
                "start_date": start_date, "end_date": end_date,
                "hourly": "pm2_5,pm10,nitrogen_dioxide,ozone",
                "timezone": "Asia/Kolkata",
            },
            timeout=20,
        )
        res.raise_for_status()
        cdf = pd.DataFrame(res.json()["hourly"]).rename(columns={"time": "timestamp"})
        cdf["timestamp"] = pd.to_datetime(cdf["timestamp"])
        cdf["city"] = city
        frames.append(cdf)
    return pd.concat(frames, ignore_index=True)


def compute_local_explanation(model, row_df: pd.DataFrame, bg_df: pd.DataFrame, features: list):
    if HAS_SHAP:
        try:
            explainer = shap.Explainer(model, bg_df[features].sample(min(200, len(bg_df)), random_state=42))
            vals = explainer(row_df[features]).values[0]
            return pd.Series(vals, index=features), "SHAP Local Contribution (µg/m³)"
        except Exception:
            pass
    base_pred = float(model.predict(row_df[features])[0])
    medians = bg_df[features].median()
    effects = {}
    for feat in features:
        temp = row_df[features].copy()
        temp[feat] = medians[feat]
        effects[feat] = base_pred - float(model.predict(temp)[0])
    return pd.Series(effects), "Local Feature Effect vs. Median (µg/m³)"


@st.cache_resource
def load_artifacts():
    df = pd.read_csv(BASE_DIR / "data" / "processed" / "kolkata_features.csv", parse_dates=["timestamp"])
    test_preds = pd.read_csv(BASE_DIR / "reports" / "test_predictions.csv", parse_dates=["timestamp"])
    bundle = joblib.load(BASE_DIR / "models" / "model.joblib")
    with open(BASE_DIR / "reports" / "metrics.json") as f:
        metrics_data = json.load(f)
    return df, test_preds, bundle, metrics_data


df, test_preds, bundle, metrics_data = load_artifacts()
model = bundle["model"]
features = bundle["features"]
best_name = metrics_data["best_model"]
test_mae = float(metrics_data["test_metrics"][best_name]["MAE"])

# --- Top Controls (City Selector + Live Refresh) ---
c_sel, c_btn = st.columns([3, 1])
with c_sel:
    selected_city = st.selectbox("Select City", list(INDIA_CITIES.keys()), index=0, label_visibility="collapsed")
with c_btn:
    refresh_clicked = st.button("Refresh Live Feed", use_container_width=True)

# Fetch live 72h data for the selected city
lat, lon = INDIA_CITIES[selected_city]
try:
    with st.spinner(f"Loading hour-by-hour feed for {selected_city}..."):
        live_df = fetch_live_city_df(lat, lon)
    if not live_df.empty:
        recent_df = live_df
        active_row = live_df.iloc[[-1]]
        data_mode = "Live Open-Meteo"
    else:
        recent_df, active_row, data_mode = df.tail(24), df.iloc[[-1]], "Local Dataset"
except Exception:
    recent_df, active_row, data_mode = df.tail(24), df.iloc[[-1]], "Local Dataset"

latest = active_row.iloc[0]
pred_24h = float(model.predict(active_row[features])[0])
subidx, cat, color, tip = pm25_to_cpcb_subindex(pred_24h)

# Weather.com Banner + Sub-Nav
render_twc_banner(selected_city, latest["timestamp"], data_mode, pred_24h, test_mae, cat)
render_row_nav()

# ================= ROW 1: WEATHER.COM HOUR-BY-HOUR ACCORDION =================
render_section_header("row-hourly", f"Hour-by-Hour Forecast — {selected_city}", "Click any hour row to expand detailed PM2.5, Humidity, Wind, and Pollutant readings.")
render_widget_grid(latest, pred_24h, test_mae, subidx, cat, color)
render_hourly_accordion(recent_df, pm25_to_cpcb_subindex)

# ================= ROW 2: HISTORICAL TRENDS =================
render_section_header("row-historical", "Historical Pollution & Smog Patterns", "Explore multi-pollutant time series and hourly smog heatmaps.")
pollutant_map = {
    "PM2.5 (µg/m³)": "pm2_5",
    "PM10 (µg/m³)": "pm10",
    "Nitrogen Dioxide — NO₂ (µg/m³)": "nitrogen_dioxide",
    "Sulphur Dioxide — SO₂ (µg/m³)": "sulphur_dioxide",
    "Carbon Monoxide — CO (µg/m³)": "carbon_monoxide",
    "Ozone — O₃ (µg/m³)": "ozone",
}
f1, f2, f3 = st.columns([1.2, 1.8, 0.9])
selected_label = f1.selectbox("Pollutant", list(pollutant_map.keys()))
selected_col = pollutant_map[selected_label]
min_d, max_d = df["timestamp"].min().date(), df["timestamp"].max().date()
date_range = f2.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered_df = df.loc[(df["timestamp"].dt.date >= date_range[0]) & (df["timestamp"].dt.date <= date_range[1])]
else:
    filtered_df = df

with f3:
    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
    st.download_button(
        "Download CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="aerosense_historical.csv",
        mime="text/csv",
        use_container_width=True,
    )

c_h1, c_h2 = st.columns([1.35, 1], gap="large")
with c_h1:
    fig_hist = px.line(filtered_df, x="timestamp", y=selected_col, color_discrete_sequence=["#1B4DE4"])
    st.plotly_chart(style_plotly(fig_hist, f"{selected_label} Over Time"), use_container_width=True)
with c_h2:
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    heat_df = filtered_df.groupby(["day_of_week", "hour"])[selected_col].mean().unstack(fill_value=np.nan)
    heat_df.index = [day_names[i] for i in heat_df.index]
    fig_heat = px.imshow(heat_df, color_continuous_scale="YlOrRd", aspect="auto")
    st.plotly_chart(style_plotly(fig_heat, "Hourly Smog Heatmap"), use_container_width=True)

# ================= ROW 3: 24H AI SIMULATOR =================
render_section_header("row-simulator", "24-Hour Weather Simulator & Feature Drivers", "Adjust weather sliders to test live ML model sensitivity.")
base_row = active_row.copy()
base_pred = float(model.predict(base_row[features])[0])
persistence_pred = float(base_row["pm2_5"].values[0])

s1, s2, s3, s4 = st.columns(4)
sim_temp = s1.slider("Temperature (°C)", 5.0, 48.0, float(base_row["temperature_2m"].values[0]), 0.5)
sim_hum = s2.slider("Humidity (%)", 10.0, 100.0, float(base_row["relative_humidity_2m"].values[0]), 1.0)
sim_wind = s3.slider("Wind Speed (km/h)", 0.0, 60.0, float(base_row["wind_speed_10m"].values[0]), 0.5)
sim_rain = s4.slider("Precipitation (mm)", 0.0, 50.0, float(base_row["precipitation"].values[0]), 0.5)

sim_row = base_row.copy()
sim_row["temperature_2m"] = sim_temp
sim_row["relative_humidity_2m"] = sim_hum
sim_row["wind_speed_10m"] = sim_wind
sim_row["precipitation"] = sim_rain

sim_pred = float(model.predict(sim_row[features])[0])
sim_subidx, sim_cat, _, _ = pm25_to_cpcb_subindex(sim_pred)

m1, m2, m3 = st.columns(3)
m1.metric("Simulated 24h Forecast", f"{sim_pred:.1f} ± {test_mae:.1f} µg/m³", delta=f"{sim_pred - base_pred:+.1f}")
m2.metric("Persistence Baseline", f"{persistence_pred:.1f} µg/m³")
m3.metric("Simulated CPCB Category", f"{sim_cat} ({sim_subidx})")

contrib, contrib_label = compute_local_explanation(model, sim_row, df, features)
top_contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).head(8).index).sort_values()
fig_local = px.bar(
    top_contrib, orientation="h",
    labels={"value": contrib_label, "index": "Feature"},
    color=top_contrib.values, color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
)
fig_local.update_layout(showlegend=False, coloraxis_showscale=False)
st.plotly_chart(style_plotly(fig_local, "Why This Prediction? (Association, Not Causation)"), use_container_width=True)

# ================= ROW 4: ALL MAJOR INDIAN CITIES =================
render_section_header("row-cities", "All Major Indian Cities Comparison", "Compare 14-day hourly air quality across 34 Indian cities.")
cc1, cc2 = st.columns([2.2, 1])
selected_cities = cc1.multiselect("Select Indian Cities", list(INDIA_CITIES.keys()), default=["Howrah", "Kolkata", "Delhi", "Mumbai", "Bengaluru"])
comp_pollutant = cc2.selectbox("Comparison Pollutant", ["pm2_5", "pm10", "nitrogen_dioxide", "ozone"])

if selected_cities:
    try:
        with st.spinner("Fetching 14-day data for selected cities..."):
            comp_df = fetch_city_comparison({c: INDIA_CITIES[c] for c in selected_cities}, days=14)
        c_c1, c_c2 = st.columns([1.6, 1], gap="large")
        with c_c1:
            fig_city = px.line(comp_df, x="timestamp", y=comp_pollutant, color="city")
            st.plotly_chart(style_plotly(fig_city, f"14-Day Hourly {comp_pollutant.upper()} Comparison"), use_container_width=True)
        with c_c2:
            st.dataframe(comp_df.groupby("city")[comp_pollutant].agg(["mean", "max", "min"]).round(1), use_container_width=True)
    except Exception as e:
        st.error(f"Could not fetch city data: {e}")

# ================= ROW 5: MODEL EVALUATION =================
render_section_header("row-evaluation", "Chronological Model Evaluation", "Unseen test-set performance comparing baseline and ML models.")
st.dataframe(pd.DataFrame(metrics_data["test_metrics"]).T, use_container_width=True)

upper = test_preds["predicted_pm25_24h"] + test_mae
lower = (test_preds["predicted_pm25_24h"] - test_mae).clip(lower=0)

ev1, ev2 = st.columns([1.4, 1], gap="large")
with ev1:
    fig_eval = go.Figure()
    fig_eval.add_trace(go.Scatter(
        x=pd.concat([test_preds["timestamp"], test_preds["timestamp"][::-1]]),
        y=pd.concat([upper, lower[::-1]]),
        fill="toself", fillcolor="rgba(27, 77, 228, 0.15)",
        line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip",
        name=f"±MAE Band (±{test_mae:.1f})",
    ))
    fig_eval.add_trace(go.Scatter(x=test_preds["timestamp"], y=test_preds["target_pm25_24h"], name="Actual PM2.5", line=dict(color="#16A34A")))
    fig_eval.add_trace(go.Scatter(x=test_preds["timestamp"], y=test_preds["predicted_pm25_24h"], name=f"Predicted ({best_name})", line=dict(color="#1B4DE4")))
    st.plotly_chart(style_plotly(fig_eval, "Actual vs. Predicted PM2.5 (Unseen Test Period)"), use_container_width=True)

with ev2:
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
        fig_imp = px.bar(imp, orientation="h", color_discrete_sequence=["#1B4DE4"])
        st.plotly_chart(style_plotly(fig_imp, "Global Feature Importance"), use_container_width=True)

st.download_button(
    "Download Test Predictions (CSV)",
    data=test_preds.to_csv(index=False).encode("utf-8"),
    file_name="aerosense_test_predictions.csv",
    mime="text/csv",
)

# ================= ROW 6: ABOUT =================
render_section_header("row-about", "About & Responsible AI", "Methodology boundaries, CPCB standard separation, and prototype disclaimers.")
render_about_card()