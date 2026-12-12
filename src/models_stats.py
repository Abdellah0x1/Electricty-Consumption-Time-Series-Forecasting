"""ARIMA-family forecasts for the rolling origins in src.evaluate."""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data import TETOUAN_WEATHER

# The monthly series is in MW. Fit in GW for numerical stability.
MW_PER_GW = 1_000
HOURLY_HISTORY = 8 * 168


@dataclass(frozen=True)
class MonthlyModel:
    """An ARIMA order, optionally with a 12-month seasonal component."""

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def name(self):
        if self.seasonal_order[-1]:
            return f"SARIMA{self.order}{self.seasonal_order}"
        return f"ARIMA{self.order}"

    def fit(self, train):
        model = ARIMA(train["y"] / MW_PER_GW, order=self.order,
                      seasonal_order=self.seasonal_order, missing="raise")
        fit = model.fit(method_kwargs={"maxiter": 150})
        if not fit.mle_retvals["converged"]:
            raise RuntimeError(f"{self.name} failed to converge through {train.index[-1]}")
        return fit

    def forecast(self, train, horizon):
        """Point forecasts and pointwise 95% prediction intervals, all in MW."""
        prediction = self.fit(train).get_forecast(steps=horizon)
        bounds = prediction.conf_int(alpha=0.05)
        return pd.DataFrame({
            "y_pred": prediction.predicted_mean,
            "lower_95": bounds.iloc[:, 0],
            "upper_95": bounds.iloc[:, 1],
        }) * MW_PER_GW

    def fit_predict(self, train: pd.DataFrame, horizon: int,
                    exog_future: pd.DataFrame | None = None) -> pd.Series:
        return self.forecast(train, horizon)["y_pred"]


def fourier_terms(hours):
    """Daily and weekly harmonics, using the same time origin across the split."""
    return np.column_stack([
        wave(2 * np.pi * k * hours / period)
        for period, harmonics in [(24, 4), (168, 3)]
        for k in range(1, harmonics + 1)
        for wave in (np.sin, np.cos)
    ])


def _hourly_forecast(train, horizon, fourier, exog_future=None):
    # A fixed local window keeps repeated hourly fits tractable and adapts
    # the daily load profile as seasons change. Only past rows enter the fit.
    recent = train.tail(HOURLY_HISTORY)
    y = recent["y"]
    center, scale = y.mean(), y.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Hourly training load must have positive, finite variance")

    x_train = x_future = None
    if fourier:
        terms = fourier_terms(np.arange(len(y) + horizon))
        x_train, x_future = terms[:len(y)], terms[len(y):]
        if exog_future is not None:
            expected = pd.date_range(y.index[-1] + pd.Timedelta(hours=1),
                                     periods=horizon, freq="h")
            if not exog_future.index.equals(expected):
                raise ValueError("Weather timestamps must match the forecast horizon")
            # Only the five known weather fields are allowed, never the target.
            weather = recent[TETOUAN_WEATHER]
            mean, std = weather.mean(), weather.std().replace(0, 1)
            x_train = np.column_stack([x_train, (weather - mean) / std])
            x_future = np.column_stack([x_future, (exog_future[TETOUAN_WEATHER] - mean) / std])

    # ARIMA(2,0,0) errors in both runs. Seasonality comes from Fourier regressors.
    model = SARIMAX((y - center) / scale, exog=x_train, order=(2, 0, 0),
                    concentrate_scale=True, missing="raise")
    # L-BFGS can stall on very persistent hourly errors. Retry the same
    # likelihood with a derivative-free optimizer, never a different forecast.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = model.fit(disp=False, maxiter=100)
    if not fit.mle_retvals["converged"]:
        fit = model.fit(method="powell", start_params=fit.params, disp=False, maxiter=100)
    if not fit.mle_retvals["converged"]:
        raise RuntimeError(f"Hourly fit failed to converge through {y.index[-1]}")
    return center + scale * fit.forecast(steps=horizon, exog=x_future)


def hourly_arima(train: pd.DataFrame, horizon: int,
                 exog_future: pd.DataFrame | None = None) -> pd.Series:
    """Nonseasonal hourly reference, with no weather or calendar inputs."""
    return _hourly_forecast(train, horizon, fourier=False)


def hourly_sarimax(train: pd.DataFrame, horizon: int,
                   exog_future: pd.DataFrame | None = None) -> pd.Series:
    """Fourier regression with ARIMA errors. Future weather is optional."""
    return _hourly_forecast(train, horizon, fourier=True, exog_future=exog_future)
