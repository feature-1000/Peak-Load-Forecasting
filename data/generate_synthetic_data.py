"""Generate schema-compatible demonstration data without using private records."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COUNTIES = {
    "上栗县": 0.8,
    "市辖区": 1.7,
    "芦溪县": -0.4,
    "莲花县": -1.1,
}


def build_synthetic_data(
    output_dir: Path,
    start_date: str = "2021-01-01",
    days: int = 1095,
    seed: int = 42,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=days, freq="D")
    rows: list[dict[str, float | int | str]] = []

    for date in dates:
        annual = 12 * np.sin(2 * np.pi * (date.dayofyear - 105) / 365.25)
        for county, county_offset in COUNTIES.items():
            station_id = 57780 + list(COUNTIES).index(county)
            for hour in range(24):
                diurnal = 5.5 * np.sin(2 * np.pi * (hour - 8) / 24)
                temperature = 18 + annual + diurnal + county_offset + rng.normal(0, 1.1)
                humidity = np.clip(
                    72 - 0.8 * (temperature - 18)
                    - 8 * np.sin(2 * np.pi * (hour - 8) / 24)
                    + rng.normal(0, 5),
                    18,
                    100,
                )
                wet = rng.random() < (0.07 + 0.07 * (humidity > 85))
                precipitation = rng.gamma(1.2, 1.8) if wet else 0.0
                wind = max(0.0, rng.gamma(2.0, 0.7))
                dew_point = temperature - (100 - humidity) / 5
                ground_temp = temperature + 1.5 * np.sin(2 * np.pi * (hour - 10) / 24)
                vapor_pressure = 6.11 * np.exp(17.27 * dew_point / (237.3 + dew_point))
                rows.append(
                    {
                        "区站号": station_id,
                        "站名": f"模拟站-{county}",
                        "县（市、区）": county,
                        "年": date.year,
                        "月": date.month,
                        "日": date.day,
                        "时": hour,
                        "气温": round(temperature, 2),
                        "相对湿度": round(humidity, 2),
                        "1小时降水量": round(precipitation, 2),
                        "2分钟平均风速": round(wind, 2),
                        "露点温度": round(dew_point, 2),
                        "地面温度": round(ground_temp, 2),
                        "水汽压": round(vapor_pressure, 2),
                    }
                )

    weather = pd.DataFrame(rows)
    daily_weather = (
        weather.loc[weather["时"].between(10, 22)]
        .groupby(["年", "月", "日"], as_index=False)
        .agg(max_temp=("气温", "max"), mean_humidity=("相对湿度", "mean"))
    )
    date_parts = daily_weather.rename(columns={"年": "year", "月": "month", "日": "day"})
    daily_weather["date"] = pd.to_datetime(date_parts[["year", "month", "day"]])
    seasonal = 65 * np.sin(
        2 * np.pi * (daily_weather["date"].dt.dayofyear - 20) / 365.25
    )
    temperature_effect = 7.0 * np.abs(daily_weather["max_temp"] - 20)
    weekday_effect = np.where(daily_weather["date"].dt.dayofweek < 5, 38, -28)
    trend = np.linspace(0, 55, len(daily_weather))
    noise = rng.normal(0, 30, len(daily_weather))
    peak_load = np.clip(
        760 + seasonal + temperature_effect + weekday_effect + trend + noise,
        650,
        1393,
    )
    load = pd.DataFrame(
        {
            "date": daily_weather["date"].dt.strftime("%Y-%m-%d"),
            "peak_load": np.round(peak_load, 2),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    load_path = output_dir / "dataset.csv"
    weather_path = output_dir / "气象资料（国家站）.xlsx"
    load.to_csv(load_path, index=False)
    with pd.ExcelWriter(weather_path, engine="openpyxl") as writer:
        for year, part in weather.groupby("年", sort=True):
            part.to_excel(writer, sheet_name=str(year), index=False)
    return load_path, weather_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--days", type=int, default=1095)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    load_path, weather_path = build_synthetic_data(
        args.output_dir, args.start_date, args.days, args.seed
    )
    print(f"Created {load_path}")
    print(f"Created {weather_path}")
    print("These files are synthetic and are excluded by .gitignore.")


if __name__ == "__main__":
    main()
