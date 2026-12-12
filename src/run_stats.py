"""Run with python -m src.run_stats [monthly|hourly] from the repository root."""
import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.evaluate import TASKS, compute_metrics, evaluate, save_results, split
from src.models_stats import HOURLY_HISTORY, MonthlyModel, hourly_arima, hourly_sarimax

RESULTS = Path(__file__).resolve().parents[1] / "results"
MONTHLY = "pjme_monthly"
CANDIDATES = {
    "ARIMA": [MonthlyModel(order) for order in [
        (1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (2, 0, 2),
        (1, 1, 0), (0, 1, 1), (2, 1, 0),
    ]],
    "SARIMA": [
        MonthlyModel(order, season)
        for order in [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)]
        for season in [(1, 1, 0, 12), (0, 1, 1, 12)]
    ],
}


def seasonal_naive(train, horizon, exog_future=None, *, m):
    """Repeat the last complete season, even for horizons longer than m."""
    return np.resize(train["y"].iloc[-m:].to_numpy(), horizon)


def select_monthly(train):
    """Compare five disjoint, one-year forecast windows inside training only."""
    h = TASKS[MONTHLY].horizon
    origins = range(len(train) - 5 * h, len(train), h)
    if origins.start < 3 * h:
        raise ValueError("Need at least three years before the first inner forecast")
    winners, rows = {}, []
    for family, candidates in CANDIDATES.items():
        scores = []
        for model in candidates:
            predictions = pd.concat([model.fit_predict(train.iloc[:i], h) for i in origins])
            actual = train["y"].iloc[origins.start:]
            if not predictions.index.equals(actual.index) or not np.isfinite(predictions).all():
                raise ValueError(f"Invalid historical forecasts from {model.name}")
            metrics = compute_metrics(actual, predictions)
            rows.append({"family": family, "model": model.name, **metrics})
            scores.append(metrics["mae"])
        winners[family] = candidates[np.argmin(scores)]
    ranking = pd.DataFrame(rows).sort_values(["family", "mae"], ignore_index=True)
    return winners, ranking


def diagnostics(model, history):
    """Ljung–Box tests on standardized one-step errors before the first test origin."""
    fit = model.fit(history)
    errors = fit.filter_results.standardized_forecasts_error[0, fit.loglikelihood_burn:]
    p, _, q = model.order
    P, _, Q, _ = model.seasonal_order
    table = acorr_ljungbox(errors, lags=[12, 24], model_df=p + q + P + Q)
    return table.rename_axis("lag").reset_index().assign(model=model.name)


def run_monthly(output: Path):
    """Write results to a fresh output directory and return the selected models."""
    data = TASKS[MONTHLY].load()
    train, val, _ = split(MONTHLY, data)
    winners, ranking = select_monthly(train)
    ranking.to_csv(output / "monthly_selection.csv", index=False)
    checks = [diagnostics(model, pd.concat([train, val])) for model in winners.values()]
    pd.concat(checks).to_csv(output / "monthly_diagnostics.csv", index=False)

    forecasts = []
    for period in ("val", "test"):
        baseline = evaluate(partial(seasonal_naive, m=12), MONTHLY, period, df=data)
        save_results(baseline, "Seasonal Naive (m=12)", path=output / "monthly_scores.csv")
        for family, model in winners.items():
            intervals = []

            def predict(history, horizon, exog_future=None):
                frame = model.forecast(history, horizon)
                intervals.append(frame[["lower_95", "upper_95"]])
                return frame["y_pred"]

            result = evaluate(predict, MONTHLY, period, df=data)
            save_results(result, family, notes=model.name, path=output / "monthly_scores.csv")
            bands = pd.concat(intervals)
            points = result["forecasts"]
            if not bands.index.equals(pd.DatetimeIndex(points["datetime"])):
                raise ValueError("Prediction intervals do not align with evaluation dates")
            forecasts.append(points.assign(
                model=family, period=period, lower_95=bands["lower_95"].to_numpy(),
                upper_95=bands["upper_95"].to_numpy(),
                seasonal_naive=baseline["forecasts"]["y_pred"].to_numpy(),
            ))
    pd.concat(forecasts).to_csv(output / "monthly_forecasts.csv", index=False)
    return winners


def run_hourly(output):
    for task, horizon in [("pjme_hourly", 24), ("pjme_hourly", 168), ("tetouan_hourly", 24)]:
        data = TASKS[task].load()
        history = f"Last {HOURLY_HISTORY} hours. ARIMA(2,0,0) errors."
        models = [
            ("Seasonal Naive (m=24)", partial(seasonal_naive, m=24), False, ""),
            ("Seasonal Naive (m=168)", partial(seasonal_naive, m=168), False, ""),
            ("ARIMA", hourly_arima, False, history),
            ("SARIMAX + Fourier", hourly_sarimax, False, history),
        ]
        if task == "tetouan_hourly":
            models.append(("SARIMAX + Fourier + weather", hourly_sarimax, True,
                           history + " Measured future weather (perfect forecast)."))
        for period in ("val", "test"):
            for name, model, weather, notes in models:
                result = evaluate(model, task, period, horizon=horizon, use_exog=weather, df=data)
                save_results(result, name, notes=notes, path=output / "hourly_scores.csv")
                print(task, horizon, period, name, round(result["mae"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["monthly", "hourly"], nargs="?", default="monthly")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    # A rerun replaces only its own outputs and never appends duplicate scores.
    with TemporaryDirectory(dir=RESULTS) as temp:
        output = Path(temp)
        if args.part == "monthly":
            run_monthly(output)
        else:
            run_hourly(output)
        for file in output.glob("*.csv"):
            file.replace(RESULTS / file.name)
    print(pd.read_csv(RESULTS / f"{args.part}_scores.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
