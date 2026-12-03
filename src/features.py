from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

w_df = pd.read_csv(RAW_DIR / "kolkata_weather.csv")
aq_df = pd.read_csv(RAW_DIR / "kolkata_air_quality.csv")

df = pd.merge(aq_df, w_df, on="timestamp", how="inner")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Calendar features
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month

# Strictly past-only lag and rolling features for PM2.5
df["pm25_lag_1h"] = df["pm2_5"].shift(1)
df["pm25_lag_24h"] = df["pm2_5"].shift(24)
df["pm25_lag_48h"] = df["pm2_5"].shift(48)
df["pm25_roll_mean_24h"] = df["pm2_5"].rolling(window=24).mean()
df["pm25_roll_std_24h"] = df["pm2_5"].rolling(window=24).std()

# Target: PM2.5 exactly 24 hours in the future
df["target_pm25_24h"] = df["pm2_5"].shift(-24)

# Drop rows with NaNs created by lagging/shifting
df_clean = df.dropna().reset_index(drop=True)
out_path = PROCESSED_DIR / "kolkata_features.csv"
df_clean.to_csv(out_path, index=False)

print(f"Saved {len(df_clean)} clean rows to {out_path}")