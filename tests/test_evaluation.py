import unittest

import numpy as np

from peak_load_forecasting.evaluation import regression_metrics_mw


class EvaluationTests(unittest.TestCase):
    def test_metrics_are_computed_in_original_units(self) -> None:
        actual = np.array([800.0, 1000.0, 1200.0])
        predicted = np.array([810.0, 980.0, 1230.0])
        metrics = regression_metrics_mw(actual, predicted)
        errors = predicted - actual
        self.assertAlmostEqual(metrics["MSE_MW2"], np.mean(errors**2))
        self.assertAlmostEqual(metrics["RMSE_MW"], np.sqrt(np.mean(errors**2)))
        self.assertAlmostEqual(metrics["MAE_MW"], np.mean(np.abs(errors)))
        self.assertLess(metrics["MAPE_pct"], 3.0)

    def test_r2_is_invariant_to_linear_units(self) -> None:
        actual = np.array([800.0, 1000.0, 1200.0])
        predicted = np.array([810.0, 980.0, 1230.0])
        mw = regression_metrics_mw(actual, predicted)["R2"]
        scaled = regression_metrics_mw((actual - 1000) / 100, (predicted - 1000) / 100)["R2"]
        self.assertAlmostEqual(mw, scaled)


if __name__ == "__main__":
    unittest.main()
