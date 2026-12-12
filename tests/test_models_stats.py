"""Run with python -m unittest discover -s tests."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.data import load_pjme, load_tetouan
from src.evaluate import compute_metrics, evaluate, split
from src.models_stats import MonthlyModel, fourier_terms, hourly_arima, hourly_sarimax
from src.run_stats import MONTHLY, run_monthly, seasonal_naive


class MonthlyTests(unittest.TestCase):
    def test_forecast_uses_only_available_history(self):
        data = load_pjme("MS")
        model = MonthlyModel((1, 0, 0), (0, 1, 1, 12))
        train, val, _ = split(MONTHLY, data)
        reference = model.forecast(train, 12)
        self.assertTrue(reference.index.equals(val.index))
        changed = data.copy()
        changed.loc[val.index, "y"] *= 2
        result = evaluate(model.fit_predict, MONTHLY, "val", df=changed)
        np.testing.assert_allclose(result["forecasts"].y_pred, reference.y_pred)

    def test_full_run_and_pooled_scores(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            run_monthly(path)
            scores = pd.read_csv(path / "monthly_scores.csv")
            points = pd.read_csv(path / "monthly_forecasts.csv", parse_dates=["origin", "datetime"])
            ranking = pd.read_csv(path / "monthly_selection.csv")
            diagnostics = pd.read_csv(path / "monthly_diagnostics.csv")
        self.assertEqual(len(scores), 6)
        self.assertEqual(len(points), 2 * (1 + 13) * 12)
        self.assertFalse(points.duplicated(["model", "origin", "datetime"]).any())
        self.assertTrue((points.lower_95 < points.y_pred).all())
        self.assertTrue((points.y_pred < points.upper_95).all())
        self.assertEqual(set(diagnostics.lag), {12, 24})
        data = load_pjme("MS")["y"]
        for (model, period), block in points.groupby(["model", "period"]):
            self.assertEqual(block.origin.nunique(), 1 if period == "val" else 13)
            for origin, window in block.groupby("origin"):
                expected = pd.date_range(origin, periods=12, freq="MS")
                self.assertTrue(expected.equals(pd.DatetimeIndex(window.datetime)))
                np.testing.assert_allclose(window.y_true, data.loc[expected])
                np.testing.assert_allclose(window.seasonal_naive, data.loc[expected - pd.DateOffset(years=1)])
            row = scores[(scores.model == model) & (scores.period == period)].iloc[0]
            best = ranking[ranking.family == model].sort_values("mae").iloc[0]
            self.assertEqual(row.notes, best.model)
            for key, value in compute_metrics(block.y_true, block.y_pred).items():
                self.assertAlmostEqual(row[key], value)


class HourlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, val, _ = split("tetouan_hourly", load_tetouan())
        cls.train = train
        cls.future = val.iloc[:24].drop(columns="y")

    def test_daily_naive_repeats_for_a_week(self):
        expected = np.tile(self.train["y"].tail(24), 7)
        np.testing.assert_array_equal(seasonal_naive(self.train, 168, m=24), expected)

    def test_fourier_phases_and_week_ahead(self):
        np.testing.assert_allclose(fourier_terms(np.arange(24)),
                                   fourier_terms(np.arange(168, 192)), atol=1e-12)
        index = pd.date_range(self.future.index[0], periods=168, freq="h")
        for model in [hourly_arima, hourly_sarimax]:
            forecast = model(self.train[["y"]], 168)
            self.assertTrue(index.equals(forecast.index))
            self.assertTrue(np.isfinite(forecast).all())

    def test_weather_alignment_and_target_exclusion(self):
        with self.assertRaisesRegex(ValueError, "timestamps"):
            hourly_sarimax(self.train, 24, self.future.iloc[::-1])
        forecast = hourly_sarimax(self.train, 24, self.future)
        self.assertTrue(forecast.index.equals(self.future.index))
        with_target = hourly_sarimax(self.train, 24, self.future.assign(y=1e9))
        np.testing.assert_allclose(forecast, with_target)


if __name__ == "__main__":
    unittest.main()
