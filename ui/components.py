from pathlib import Path
import pandas as pd
import streamlit as st

UI_DIR = Path(__file__).resolve().parent


def inject_ui():
    css = (UI_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def style_plotly(fig, title=None):
    """Applies clean Weather.com light-card styling to Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#1A31C5",
        plot_bgcolor="#1681EC",
        font=dict(family="Inter, sans-serif", color="#0F172A"),
        title=title if title else fig.layout.title.text,
        margin=dict(l=14, r=14, t=44, b=16),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#D0D535", zeroline=False)
    fig.update_yaxes(gridcolor="#75E117", zeroline=False)
    return fig


def render_twc_banner(city_name: str, timestamp, data_mode: str, pred_24h: float, test_mae: float, cat: str):
    html = (
        f'<div class="twc-banner">'
        f'<h1 class="twc-city-title">Hourly Air Quality &amp; Weather — {city_name}, India</h1>'
        f'<div class="twc-timestamp">'
        f'<span class="twc-live-dot"></span>'
        f'<span>As of {timestamp} IST • {data_mode} • 24h AI Forecast: <strong>{pred_24h:.1f} ± {test_mae:.1f} µg/m³ ({cat})</strong></span>'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_row_nav():
    st.markdown(
        """
        <nav class="twc-nav" aria-label="Section Navigation">
            <a href="#row-hourly">Hourly Forecast</a>
            <a href="#row-historical">Historical Trends</a>
            <a href="#row-simulator">24h AI Simulator</a>
            <a href="#row-cities">All India Cities</a>
            <a href="#row-evaluation">Model Evaluation</a>
            <a href="#row-about">About &amp; Ethics</a>
        </nav>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(anchor_id: str, title: str, subtitle: str):
    st.markdown(
        f'<div id="{anchor_id}" class="twc-section-header">'
        f'<div><h3 class="twc-section-title">{title}</h3><p class="twc-section-sub">{subtitle}</p></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_widget_grid(latest, pred_24h: float, test_mae: float, subidx: int, cat: str, color: str):
    html = (
        '<div class="widget-grid">'
        f'<div class="twc-mini-card"><div class="widget-label">24H AI PM2.5 FORECAST</div>'
        f'<div class="widget-value" style="color:#1B4DE4;">{pred_24h:.1f} µg/m³</div>'
        f'<div class="widget-desc">Uncertainty: ±{test_mae:.1f} µg/m³</div></div>'
        f'<div class="twc-mini-card"><div class="widget-label">CPCB PM2.5 SUB-INDEX</div>'
        f'<div class="widget-value" style="color:{color};">{subidx} ({cat})</div>'
        f'<div class="widget-desc">Latest PM2.5: {latest["pm2_5"]:.1f} µg/m³</div></div>'
        f'<div class="twc-mini-card"><div class="widget-label">TEMPERATURE &amp; HUMIDITY</div>'
        f'<div class="widget-value">{latest["temperature_2m"]:.1f}°C</div>'
        f'<div class="widget-desc">Humidity: {latest["relative_humidity_2m"]:.0f}% • Rain: {latest["precipitation"]:.1f} mm</div></div>'
        f'<div class="twc-mini-card"><div class="widget-label">WIND &amp; PM10</div>'
        f'<div class="widget-value">{latest["wind_speed_10m"]:.1f} km/h</div>'
        f'<div class="widget-desc">Dir: {latest["wind_direction_10m"]:.0f}° • PM10: {latest["pm10"]:.0f} µg/m³</div></div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_hourly_accordion(recent_df: pd.DataFrame, aqi_fn):
    """Renders Weather.com-style expandable hour-by-hour accordion rows."""
    rows_html = ['<div class="hourly-list">']
    for idx, (_, r) in enumerate(recent_df.tail(12).iloc[::-1].iterrows()):
        ts = pd.to_datetime(r["timestamp"])
        hr_str = ts.strftime("%I:%M %p").lstrip("0")
        pm25 = float(r["pm2_5"])
        temp = float(r["temperature_2m"])
        rain = float(r["precipitation"])
        wind = float(r["wind_speed_10m"])
        hum = float(r["relative_humidity_2m"])
        pm10 = float(r["pm10"])
        no2 = float(r["nitrogen_dioxide"])
        subidx, cat, color, _ = aqi_fn(pm25)

        if rain > 0.2:
            icon, cond = "🌧️", "Showers"
        elif pm25 > 90:
            icon, cond = "🌫️", "Hazy / Smog"
        elif 6 <= ts.hour <= 18:
            icon, cond = "⛅", "Partly Sunny"
        else:
            icon, cond = "🌙", "Clear Night"

        open_attr = " open" if idx == 0 else ""
        rows_html.append(
            f'<details class="hour-row"{open_attr}>'
            f'<summary>'
            f'<span class="hr-time">{hr_str}</span>'
            f'<span class="hr-temp">{temp:.0f}°C</span>'
            f'<span class="hr-cond"><span class="hr-icon">{icon}</span>{cond}</span>'
            f'<span><span class="hr-aqi-pill" style="background:{color};">AQI {subidx} • {cat}</span></span>'
            f'<span class="hr-rain">💧 {rain:.1f} mm</span>'
            f'<span class="hr-wind">💨 {wind:.0f} km/h</span>'
            f'<span class="hr-chevron">▾</span>'
            f'</summary>'
            f'<div class="hr-details">'
            f'<div class="hr-detail-box"><div class="hr-detail-label">PM2.5 Concentration</div><div class="hr-detail-val">{pm25:.1f} µg/m³</div></div>'
            f'<div class="hr-detail-box"><div class="hr-detail-label">Humidity</div><div class="hr-detail-val">{hum:.0f}%</div></div>'
            f'<div class="hr-detail-box"><div class="hr-detail-label">PM10 / NO₂</div><div class="hr-detail-val">{pm10:.0f} / {no2:.1f} µg/m³</div></div>'
            f'<div class="hr-detail-box"><div class="hr-detail-label">Wind Direction</div><div class="hr-detail-val">{r["wind_direction_10m"]:.0f}° ({wind:.1f} km/h)</div></div>'
            f'</div>'
            f'</details>'
        )
    rows_html.append("</div>")
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_about_card():
    st.markdown(
        """
        <div class="twc-card">
            <h4 style="margin-top:0; color:#0F172A;">About AeroSense AI — Responsible AI &amp; Data Provenance</h4>
            <ul style="color:#334155; line-height:1.7;">
                <li><strong>Scope:</strong> Software-only B.Tech project prototype (no physical IoT sensors), supporting Howrah, Kolkata, and 32+ major Indian cities.</li>
                <li><strong>Data Sources:</strong> Open-Meteo Historical Weather API (ERA5 reanalysis) &amp; Open-Meteo Air Quality API.</li>
                <li><strong>Validation:</strong> Strictly chronological 70/15/15 split with past-only lag features to prevent data leakage.</li>
                <li><strong>AQI Standard:</strong> India's CPCB PM2.5 sub-index breakpoints, kept strictly separate from WHO 2021 Guidelines and US AQI.</li>
                <li><strong>Disclaimer:</strong> Educational prototype only—not an official CPCB alert service or medical advice tool.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
