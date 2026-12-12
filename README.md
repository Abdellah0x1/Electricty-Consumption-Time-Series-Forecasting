# Electricity Consumption Time-Series Forecasting

A university machine learning project comparing **statistical** (ETS, SARIMA/SARIMAX, Prophet) and **machine learning / deep learning** (Random Forest, XGBoost/LightGBM, LSTM/GRU) models for electricity load forecasting.

**Research Question:** *Which model family performs best, and how does performance depend on the forecast horizon, history length, and availability of weather features?*

---

## Datasets

| Dataset | Granularity | Span | Target & Features | Tasks |
|---|---|---|---|---|
| **PJM East (`PJME_hourly.csv`)** | Hourly (145,366 rows) | 2002 – 2018 (~16.6 yrs) | `PJME_MW` (grid load); also resampled to monthly (~199 mos) | Short-term (**24h / 7d**) & Long-term (**12m**) |
| **Tetouan City (`Tetuan City power consumption.csv`)** | 10-min → Hourly (8,736 rows) | 2017 (1 yr) | Zone 1–3 load + **5 weather variables** (temp, humidity, wind, diffuse flows) | Short-term (**24h**) with & without weather |

Raw data is cleaned programmatically in [`src/data.py`](src/data.py) (chronological sorting, DST duplicate averaging, time-interpolation of gaps, and monthly resampling) and exported to `data/processed/`.

---

## Evaluation Protocol & Baselines

All models are evaluated chronologically (no random shuffling) via rolling-origin cross-validation in [`src/evaluate.py`](src/evaluate.py) using **MAE**, **RMSE**, and **MAPE**:

- **`pjme_hourly`**: Train `2002–2016` · Val `2017` · Test `2018-01 → 2018-08` (30 × 24h windows)
- **`pjme_monthly`**: Train `2002-01 → 2015-07` · Val `2015-08 → 2016-07` · Test `2016-08 → 2018-07` (13 × 12m origins)
- **`tetouan_hourly`**: Train `Jan–Oct 2017` · Val `Nov 2017` · Test `Dec 2017` (30 × 24h windows)

**Reference Baselines (Test Set):**

| Task | Seasonal Naive (`m`) | MAE | RMSE | MAPE |
|---|---|---|---|---|
| `pjme_hourly` | `m=168` (last week) / `m=24` (yesterday) | 3,544.8 / 2,249.2 | 4,811.4 / 2,876.5 | 10.89% / 7.20% |
| `pjme_monthly` | `m=12` (last year) | 1,598.7 | 2,164.1 | 5.01% |
| `tetouan_hourly` | `m=168` (last week) | 778.7 | 1,082.0 | 2.75% |

---

## Quick Start

```bash
# 1. Create environment & install dependencies (Python 3.11 or 3.12 recommended)
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate cleaned datasets in data/processed/
python -m src.data

# 3. Run baseline sanity check
python -m src.evaluate
```

### Shared Model Interface

Every model implements `fit_predict(train, horizon, exog_future=None)` so all results are directly comparable:

```python
from src.evaluate import evaluate, save_results

def my_model(train, horizon, exog_future=None):
    ...  # fit on train["y"] (+ exogenous columns) and return `horizon` predictions
    return predictions

result = evaluate(my_model, "pjme_hourly", period="val")
save_results(result, "my_model", notes="initial run")
```

---

## ARIMA and SARIMA

Start with [04_statistical_models.ipynb](notebooks/04_statistical_models.ipynb). It walks through the August 2016 forecast, checks residuals and compares the models across all 13 monthly test windows.

Run from the repository root after installing the dependencies above. For this section alone, NumPy, pandas, matplotlib and statsmodels are sufficient, plus Jupyter for the notebook.

```bash
python -m src.run_stats monthly
python -m src.run_stats hourly
python -m unittest discover -s tests -v
```

### PJME monthly mean load · 12 months ahead

We chose orders by the lowest MAE over five non-overlapping annual forecasts within training (August 2010 through July 2015). The orders stayed fixed during validation and testing. Each new forecast used all observations available before its start date.

| Test model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| Seasonal naïve, same month last year | 1,598.75 | 2,164.10 | 5.01% |
| ARIMA(2,0,2) | 1,798.40 | 2,410.34 | 5.92% |
| SARIMA(0,0,1)(1,1,0)₁₂ | **1,538.81** | **1,970.06** | **4.89%** |

SARIMA reduced test MAE by 3.75% versus repeating last year. The baseline narrowly won on the single validation window. The 13 test windows overlap, covering only 24 distinct months. Residual autocorrelation remains and the nominal 95% SARIMA intervals covered 87.8% of test predictions.

[Order selection](results/monthly_selection.csv) · [Validation and test scores](results/monthly_scores.csv) · [Predictions and intervals](results/monthly_forecasts.csv) · [Ljung–Box tests](results/monthly_diagnostics.csv)

### Hourly forecasts

[Hourly scores](results/hourly_scores.csv) cover PJME at 24 and 168 hours and Tetouan Zone 1 at 24 hours. Each fit uses eight recent weeks. The hourly SARIMAX model adds daily and weekly Fourier terms to ARIMA(2,0,0) errors. Only the Tetouan weather variant uses measured future weather, an assumption of perfect forecasts. Compare it separately from the runs without weather.

The commands replace their own result files. Evaluation time includes refitting and forecasting across all origins and excludes order selection. The notebook recalculates monthly results in a temporary directory and reads the saved hourly scores.

## Project Structure

```text
├── data/               # Raw datasets (unmodified) & data/processed/ (cleaned CSVs)
├── notebooks/          # EDA, baselines, and model experiments
├── src/
│   ├── data.py         # Dataset loaders and cleaning pipelines
│   ├── evaluate.py     # Chronological splits, rolling-origin CV, and metrics
│   ├── models_stats.py # Monthly ARIMA and SARIMA, hourly ARIMA and SARIMAX
│   └── run_stats.py    # Order selection, rolling forecasts, and diagnostics
├── tests/              # Forecast and evaluation checks
├── results/            # Saved evaluation metrics (CSV) and figures
├── reports/            # Final report and presentation slides
├── PROJECT_PLAN.md     # Detailed 6-week plan and task breakdown
└── requirements.txt    # Project dependencies
```
