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

## Project Structure

```text
├── data/               # Raw datasets (unmodified) & data/processed/ (cleaned CSVs)
├── notebooks/          # EDA, baselines, and model experiments
├── src/
│   ├── data.py         # Dataset loaders and cleaning pipelines
│   └── evaluate.py     # Chronological splits, rolling-origin CV, and metrics
├── results/            # Saved evaluation metrics (CSV) and figures
├── reports/            # Final report and presentation slides
├── PROJECT_PLAN.md     # Detailed 6-week plan and task breakdown
└── requirements.txt    # Project dependencies
```
