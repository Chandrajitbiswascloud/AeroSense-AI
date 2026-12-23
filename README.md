# AeroSense AI

> Interactive Streamlit dashboard for Indian city air-quality monitoring, weather scenario simulation, and 24-hour PM2.5 forecasting powered by Open-Meteo and XGBoost.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-189AB4)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

AeroSense AI uses hourly Open-Meteo weather and air-quality data for Kolkata, trains multiple regression models with strict chronological splits, and presents live observations and forecasts across 34 Indian cities through an interactive dashboard.

---

## Features

- Live 72-hour air-quality and weather feed for Kolkata and 33 other Indian cities
- 14-day multi-city pollutant comparison
- 24-hour PM2.5 forecasting with model uncertainty
- Interactive weather simulator for temperature, humidity, wind, and precipitation
- Local feature-effect explanations, with SHAP support when the optional `shap` package is installed
- Historical pollutant trends and hourly smog heatmaps
- Chronological test-set evaluation and downloadable predictions
- India CPCB PM2.5 sub-index categories and health guidance
- Downloadable historical data and test predictions

---

## Architecture

```mermaid
flowchart LR
  subgraph Data["Open-Meteo APIs"]
    ARCH["Archive Weather API"]
    AQ["Air Quality API"]
    LIVE["Live 72h Forecast API"]
  end

  subgraph Pipeline["Offline Training Pipeline"]
    ING["src/ingest.py"]
    RAW["data/raw/*.csv"]
    FEAT["src/features.py"]
    PROC["kolkata_features.csv"]
    TRN["src/train.py"]
    MOD["models/model.joblib"]
    REP["reports/metrics.json + CSV"]
  end

  subgraph App["Dashboard"]
    UI["app/streamlit_app.py"]
  end

  ARCH & AQ --> ING --> RAW --> FEAT --> PROC --> TRN
  TRN --> MOD
  TRN --> REP
  MOD & REP --> UI
  LIVE & AQ -->|"34 Indian cities"| UI
```

---

## Project Structure

```text
.
├── app/
│   └── streamlit_app.py       # Streamlit dashboard and live Open-Meteo integration
├── data/
│   ├── raw/                   # Downloaded Kolkata weather and air-quality CSV files
│   └── processed/             # Feature-engineered Kolkata dataset
├── models/
│   └── model.joblib           # Selected model and feature list
├── reports/
│   ├── metrics.json           # Validation/model-selection and test metrics
│   └── test_predictions.csv   # Unseen test-set actual and predicted values
├── src/
│   ├── ingest.py              # Downloads Kolkata historical data
│   ├── features.py            # Creates lag, rolling, calendar, and target features
│   └── train.py               # Trains and benchmarks candidate models
├── ui/
│   ├── components.py          # Streamlit UI components
│   └── styles.css             # AeroSense dashboard styling
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Requirements

- Python 3.10 or newer
- Internet access for Open-Meteo live and historical data
- Packages listed in `requirements.txt`

Clone the repository and install dependencies:

```bash
git clone https://github.com/Chandrajitbiswascloud/AeroSense-AI.git
cd AeroSense-AI
python -m pip install -r requirements.txt
```

SHAP is optional. For SHAP-backed local explanations, install it separately:

```bash
python -m pip install shap
```

---

## Run the Pipeline

Open a terminal in the project root and run:

```bash
python src/ingest.py
python src/features.py
python src/train.py
streamlit run app/streamlit_app.py
```

After the pipeline has been run, the dashboard can be launched directly with:

```bash
streamlit run app/streamlit_app.py
```

---

## Data and Feature Engineering

The ingestion script retrieves approximately one year of hourly observations for Kolkata at `22.5726, 88.3639`. Historical weather comes from Open-Meteo's archive API, while historical pollutant observations come from Open-Meteo's air-quality API.

The processed Kolkata dataset contains 8,712 rows covering 2025-11-30 through 2026-11-27.

Features include:

- PM2.5, PM10, NO2, SO2, CO, and ozone
- Temperature, humidity, wind speed, wind direction, and precipitation
- Hour of day, day of week, and month
- PM2.5 lag features at 1, 24, and 48 hours
- 24-hour PM2.5 rolling mean and standard deviation

The target is PM2.5 exactly 24 hours after the observation row. Feature engineering uses past-only lags and rolling statistics, shifts the target forward into `target_pm25_24h`, and removes rows that do not contain a complete feature or target set.

---

## Modeling

The training script uses a strict chronological `70% / 15% / 15%` train/validation/test split with no shuffling.

Candidate models:

- Persistence Baseline
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

The model with the lowest validation RMSE is saved to `models/model.joblib`. The current saved artifact identifies XGBoost as the best model.

### Current Test Metrics

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---:|---:|---:|
| Persistence Baseline | 25.544 | 34.676 | 0.458 |
| Linear Regression | 27.733 | 36.901 | 0.386 |
| Random Forest | 28.008 | 37.578 | 0.363 |
| XGBoost | 26.896 | 36.566 | 0.397 |

The 1,307 test predictions in `reports/test_predictions.csv` cover 2026-10-04 through 2026-11-27. Metrics are snapshot values recorded in `reports/metrics.json`; rerunning training updates them.

---

## Dashboard Sections

- **Hour-by-Hour Forecast:** Live recent observations, weather widgets, and expandable hourly details
- **Historical Trends:** Date-filtered pollutant charts and hourly smog heatmaps
- **24-Hour Weather Simulator:** Scenario sliders, CPCB category, persistence comparison, and feature effects
- **All India Cities:** 14-day comparison across 34 supported cities
- **Model Evaluation:** Test metrics, actual-versus-predicted charts, feature importance, and CSV download
- **About and Responsible AI:** Data sources, methodology, standard separation, and prototype limitations

---

## Responsible Use

This is an educational software prototype, not a certified CPCB forecasting service. The dashboard does not use physical IoT sensors and is not medical or emergency guidance.

CPCB PM2.5 sub-index breakpoints are displayed for interpretability and are intentionally separate from WHO 2021 guideline values and US AQI definitions. Predictions should not be used as a substitute for official alerts or local advisories.

---

## Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
