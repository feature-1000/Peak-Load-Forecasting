from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .data import WEATHER_VARS


def _safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(value).strip()).strip("_")


def flatten_weather_13h(
    forecast: pd.DataFrame,
    target_hours: tuple[int, ...] = tuple(range(10, 23)),
) -> pd.DataFrame:
    """Create raw hourly and 13-hour summary predictors for every county."""

    records: list[dict[str, float | pd.Timestamp]] = []
    for target_date, day in forecast.groupby("target_date", sort=True):
        record: dict[str, float | pd.Timestamp] = {"date": pd.Timestamp(target_date)}
        for county, county_frame in day.groupby("county", sort=True):
            prefix = _safe_name(county)
            county_frame = county_frame.set_index("hour").reindex(target_hours)
            if county_frame[list(WEATHER_VARS)].isna().any().any():
                raise ValueError(f"Incomplete 13-hour weather window on {target_date} in {county}.")
            for variable in WEATHER_VARS:
                values = county_frame[variable].astype(float)
                stem = f"{prefix}__{variable}"
                for hour, value in values.items():
                    record[f"{stem}_h{int(hour):02d}"] = float(value)
                record[f"{stem}_mean"] = float(values.sum() / 13)
                record[f"{stem}_max"] = float(values.max())
                record[f"{stem}_min"] = float(values.min())
                record[f"{stem}_std"] = float(values.std(ddof=1))
                record[f"{stem}_q25"] = float(values.quantile(0.25))
                record[f"{stem}_q75"] = float(values.quantile(0.75))
                record[f"{stem}_mean_diff"] = float(values.diff().dropna().sum() / 12)
        records.append(record)
    return pd.DataFrame.from_records(records).sort_values("date").reset_index(drop=True)


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    from chinese_calendar import is_holiday, is_workday

    result = frame.copy()
    dates = pd.to_datetime(result["date"])
    result["year"] = dates.dt.year
    result["month"] = dates.dt.month
    result["day"] = dates.dt.day
    result["day_of_week"] = dates.dt.dayofweek
    result["day_of_year"] = dates.dt.dayofyear
    result["quarter"] = dates.dt.quarter
    result["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    result["is_holiday"] = [int(is_holiday(value.date())) for value in dates]
    result["is_workday"] = [int(is_workday(value.date())) for value in dates]
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    result["dow_sin"] = np.sin(2 * np.pi * result["day_of_week"] / 7)
    result["dow_cos"] = np.cos(2 * np.pi * result["day_of_week"] / 7)
    return result


def build_model_table(
    peak_load: pd.DataFrame,
    weather_features: pd.DataFrame,
    load_lag_start: int = 1,
    load_lag_count: int = 7,
) -> pd.DataFrame:
    """Combine predictors; all load features are shifted and therefore issue-time safe."""

    if load_lag_start < 1:
        raise ValueError("load_lag_start must be at least 1.")
    load = peak_load.sort_values("date").copy()
    for lag in range(load_lag_start, load_lag_start + load_lag_count):
        load[f"peak_load_lag{lag}"] = load["peak_load"].shift(lag)
    available_history = load["peak_load"].shift(load_lag_start)
    load["peak_load_ma7"] = available_history.rolling(7).mean()
    load["peak_load_ma30"] = available_history.rolling(30).mean()
    load["peak_load_std7"] = available_history.rolling(7).std(ddof=1)
    load["peak_load_change"] = available_history.diff()

    merged = load.merge(weather_features, on="date", how="inner", validate="one_to_one")
    merged = add_calendar_features(merged)
    return merged.dropna().sort_values("date").reset_index(drop=True)


def select_model_features(
    frame: pd.DataFrame,
    max_features: int = 500,
    hourly_variables: tuple[str, ...] = (
        "temperature",
        "relative_humidity",
        "precipitation_1h",
    ),
) -> list[str]:
    excluded = {"date", "peak_load"}
    numeric = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in excluded
    ]
    hourly_pattern = re.compile(r"_h\d{2}$")
    selected = [
        column
        for column in numeric
        if not hourly_pattern.search(column)
        or any(f"__{variable}_h" in column for variable in hourly_variables)
    ]
    if len(selected) > max_features:
        raise ValueError(
            f"Feature selection produced {len(selected)} variables, exceeding the "
            f"TabPFN limit of {max_features}."
        )
    return selected


def chronological_split_index(sample_count: int, test_ratio: float = 0.2) -> int:
    split = int(sample_count * (1 - test_ratio))
    if split <= 0 or split >= sample_count:
        raise ValueError("test_ratio leaves an empty train or test set.")
    return split
