import unittest

import numpy as np
import pandas as pd

from peak_load_forecasting.data import WEATHER_VARS, build_persistence_day_ahead_forecast
from peak_load_forecasting.features import flatten_weather_13h, select_model_features


class ProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = []
        for county in ("Luxi", "Shangli"):
            for offset, hour in enumerate(range(10, 23)):
                row = {
                    "county": county,
                    "valid_time": pd.Timestamp("2023-01-01") + pd.Timedelta(hours=hour),
                    "target_date": pd.Timestamp("2023-01-01"),
                    "hour": hour,
                }
                row.update({name: float(offset) for name in WEATHER_VARS})
                rows.append(row)
        self.observed = pd.DataFrame(rows)

    def test_persistence_weather_is_available_at_issue_time(self) -> None:
        forecast = build_persistence_day_ahead_forecast(self.observed)
        self.assertTrue((forecast["source_valid_time"] <= forecast["issue_time"]).all())
        self.assertEqual(forecast["target_date"].nunique(), 1)
        self.assertEqual(forecast["target_date"].iloc[0], pd.Timestamp("2023-01-02"))
        self.assertEqual(set(forecast["lead_hours"]), set(range(11, 24)))

    def test_thirteen_hour_formula_denominators(self) -> None:
        forecast = build_persistence_day_ahead_forecast(self.observed)
        flat = flatten_weather_13h(forecast)
        values = np.arange(13, dtype=float)
        self.assertAlmostEqual(flat.loc[0, "Luxi__temperature_mean"], values.sum() / 13)
        self.assertAlmostEqual(flat.loc[0, "Luxi__temperature_std"], values.std(ddof=1))
        self.assertAlmostEqual(flat.loc[0, "Luxi__temperature_mean_diff"], 1.0)

    def test_feature_filter_respects_tabpfn_limit(self) -> None:
        data = {"date": [pd.Timestamp("2023-01-01")], "peak_load": [1000.0]}
        for variable in WEATHER_VARS:
            for hour in range(10, 23):
                data[f"Luxi__{variable}_h{hour:02d}"] = [1.0]
            data[f"Luxi__{variable}_mean"] = [1.0]
        selected = select_model_features(pd.DataFrame(data), max_features=500)
        self.assertLessEqual(len(selected), 500)
        self.assertNotIn("Luxi__wind_speed_2min_h10", selected)
        self.assertIn("Luxi__temperature_h10", selected)
        self.assertIn("Luxi__wind_speed_2min_mean", selected)


if __name__ == "__main__":
    unittest.main()
