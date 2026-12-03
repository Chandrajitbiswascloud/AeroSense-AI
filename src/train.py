from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE_DIR / "data" / "processed" / "kolkata_features.csv")

FEATURES = [
    "pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone",
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "precipitation",
    "hour", "day_of_week", "month",
    "pm25_lag_1h", "pm25_lag_24h", "pm25_lag_48h", "pm25_roll_mean_24h", "pm25_roll_std_24h",
]
TARGET = "target_pm25_24h"

# Chronological 70 / 15 / 15 split (no random shuffling)
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

X_train, y_train = train_df[FEATURES], train_df[TARGET]
X_val, y_val = val_df[FEATURES], val_df[TARGET]
X_test, y_test = test_df[FEATURES], test_df[TARGET]


def evaluate(y_true, y_pred):
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
    }


results = {}

# 1. Persistence Baseline (predicting t+24h using current pm2_5)
results["Persistence Baseline"] = evaluate(y_test, test_df["pm2_5"])

# 2. Candidate ML Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1),
}

best_name, best_model, best_rmse = None, None, float("inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    val_preds = model.predict(X_val)
    val_rmse = root_mean_squared_error(y_val, val_preds)

    test_preds = model.predict(X_test)
    results[name] = evaluate(y_test, test_preds)

    if val_rmse < best_rmse:
        best_rmse = val_rmse
        best_name = name
        best_model = model

# Save best model, test predictions, and metrics
joblib.dump({"model": best_model, "features": FEATURES, "name": best_name}, MODELS_DIR / "model.joblib")

test_output = test_df[["timestamp", "pm2_5", TARGET]].copy()
test_output["predicted_pm25_24h"] = best_model.predict(X_test)
test_output.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

with open(REPORTS_DIR / "metrics.json", "w") as f:
    json.dump({"best_model": best_name, "test_metrics": results}, f, indent=2)

print(f"\nBest Model (by Validation RMSE): {best_name}")
print(pd.DataFrame(results).T)