from pathlib import Path
from datetime import datetime, timedelta
import requests
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

LAT, LON = 22.5726, 88.3639  # Kolkata
END_DATE = (datetime.today() - timedelta(days=2)).strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=367)).strftime("%Y-%m-%d")

# 1. Fetch Historical Weather (Open-Meteo Archive API)
weather_url = "https://archive-api.open-meteo.com/v1/archive"
weather_params = {
    "latitude": LAT,
    "longitude": LON,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
    "timezone": "Asia/Kolkata",
}
w_res = requests.get(weather_url, params=weather_params, timeout=30)
w_res.raise_for_status()
w_df = pd.DataFrame(w_res.json()["hourly"])
w_df.rename(columns={"time": "timestamp"}, inplace=True)
w_df.to_csv(RAW_DIR / "kolkata_weather.csv", index=False)

# 2. Fetch Historical Air Quality (Open-Meteo Air Quality API)
aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
aq_params = {
    "latitude": LAT,
    "longitude": LON,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone",
    "timezone": "Asia/Kolkata",
}
aq_res = requests.get(aq_url, params=aq_params, timeout=30)
aq_res.raise_for_status()
aq_df = pd.DataFrame(aq_res.json()["hourly"])
aq_df.rename(columns={"time": "timestamp"}, inplace=True)
aq_df.to_csv(RAW_DIR / "kolkata_air_quality.csv", index=False)

print(f"Downloaded data from {START_DATE} to {END_DATE}")
print(f"Weather rows: {len(w_df)} | Saved to: {RAW_DIR / 'kolkata_weather.csv'}")
print(f"Air Quality rows: {len(aq_df)} | Saved to: {RAW_DIR / 'kolkata_air_quality.csv'}")