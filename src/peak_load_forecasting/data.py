from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


WEATHER_VARS = (
    "temperature",
    "relative_humidity",
    "precipitation_1h",
    "wind_speed_2min",
    "dew_point_temp",
    "ground_temp",
    "water_vapor_pressure",
)

COLUMN_MAPPING = {
    "区站号": "station_id",
    "站名": "station_name",
    "年": "year",
    "月": "month",
    "日": "day",
    "时": "hour",
    "气温": "temperature",
    "相对湿度": "relative_humidity",
    "1小时降水量": "precipitation_1h",
    "2分钟平均风速": "wind_speed_2min",
    "露点温度": "dew_point_temp",
    "地面温度": "ground_temp",
    "水汽压": "water_vapor_pressure",
    "县（市、区）": "county",
    "县市区": "county",
}

COUNTY_MAPPING = {
    "上栗县": "Shangli",
    "市辖区": "Urban_districts",
    "安源区": "Urban_districts",
    "芦溪县": "Luxi",
    "莲花县": "Lianhua",
}


def load_peak_load(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    date_candidates = ("date", "Date", "日期")
    target_candidates = ("peak_load", "Peak Load", "peak load", "最大负荷", "峰值负荷")
    date_col = next((name for name in date_candidates if name in frame.columns), None)
    target_col = next((name for name in target_candidates if name in frame.columns), None)
    if date_col is None or target_col is None:
        raise ValueError(
            "dataset.csv must contain a date column and a peak-load column. "
            f"Found: {list(frame.columns)}"
        )
    frame = frame.rename(columns={date_col: "date", target_col: "peak_load"})
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame["peak_load"] = pd.to_numeric(frame["peak_load"], errors="coerce")
    frame = frame[["date", "peak_load"]].dropna().sort_values("date")
    if frame["date"].duplicated().any():
        raise ValueError("dataset.csv contains duplicate dates.")
    return frame.reset_index(drop=True)


def standardize_weather_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns=COLUMN_MAPPING).copy()
    required = {"year", "month", "day", "hour", "county", *WEATHER_VARS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Weather workbook is missing columns: {missing}")

    frame["county"] = frame["county"].replace(COUNTY_MAPPING).astype(str).str.strip()
    numeric = ["year", "month", "day", "hour", *WEATHER_VARS]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame[list(WEATHER_VARS)] = frame[list(WEATHER_VARS)].replace(
        [999999, 99999, 9999, 999.9], np.nan
    )
    frame = frame.dropna(subset=["year", "month", "day", "hour", "county"])
    frame["valid_time"] = pd.to_datetime(
        frame[["year", "month", "day", "hour"]], errors="coerce"
    )
    frame = frame.dropna(subset=["valid_time"])
    frame["target_date"] = frame["valid_time"].dt.normalize()
    frame["hour"] = frame["valid_time"].dt.hour
    return frame


def load_observed_weather(path: str | Path, sheet_count: int = 3) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        workbook = pd.ExcelFile(path)
        sheets = workbook.sheet_names[:sheet_count]
        raw = pd.concat(
            [pd.read_excel(workbook, sheet_name=name) for name in sheets],
            ignore_index=True,
        )
    else:
        raw = pd.read_csv(path)
    observed = standardize_weather_columns(raw)
    observed = (
        observed.groupby(["county", "valid_time"], as_index=False)[list(WEATHER_VARS)]
        .mean()
        .sort_values(["county", "valid_time"])
    )
    observed["target_date"] = observed["valid_time"].dt.normalize()
    observed["hour"] = observed["valid_time"].dt.hour
    return observed


def build_persistence_day_ahead_forecast(
    observed: pd.DataFrame,
    target_hours: tuple[int, ...] = tuple(range(10, 23)),
    issue_hour_local: int = 23,
) -> pd.DataFrame:
    """Use D-1 same-hour observations as a forecast proxy for target day D."""

    source = observed.loc[observed["hour"].isin(target_hours)].copy()
    source = source.sort_values(["county", "valid_time"])
    source[list(WEATHER_VARS)] = source.groupby("county")[list(WEATHER_VARS)].ffill()
    source = source.dropna(subset=list(WEATHER_VARS))
    source = source.rename(columns={"valid_time": "source_valid_time"})
    source["target_date"] = source["source_valid_time"].dt.normalize() + pd.Timedelta(days=1)
    source["forecast_valid_time"] = source["source_valid_time"] + pd.Timedelta(days=1)
    source["issue_time"] = (
        source["target_date"] - pd.Timedelta(days=1) + pd.Timedelta(hours=issue_hour_local)
    )
    source["lead_hours"] = (
        source["forecast_valid_time"] - source["issue_time"]
    ).dt.total_seconds() / 3600
    source["hour"] = source["forecast_valid_time"].dt.hour

    if not (source["source_valid_time"] <= source["issue_time"]).all():
        raise AssertionError("A weather predictor occurs after the forecast issue time.")

    counties = sorted(source["county"].unique())
    expected_rows = len(counties) * len(target_hours)
    row_count = source.groupby("target_date").size()
    variable_count = source.groupby("target_date")[list(WEATHER_VARS)].count()
    complete_dates = row_count.index[
        (row_count == expected_rows)
        & variable_count.eq(expected_rows).all(axis=1)
    ]
    forecast = source.loc[source["target_date"].isin(complete_dates)].copy()
    if forecast.empty:
        raise ValueError("No complete day-ahead weather days remain after validation.")
    return forecast.sort_values(["target_date", "county", "hour"]).reset_index(drop=True)


def observed_weather_for_eda(
    observed: pd.DataFrame, target_hours: tuple[int, ...] = tuple(range(10, 23))
) -> pd.DataFrame:
    return observed.loc[observed["hour"].isin(target_hours)].copy().reset_index(drop=True)
