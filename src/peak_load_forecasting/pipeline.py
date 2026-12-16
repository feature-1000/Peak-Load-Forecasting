from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import PipelineConfig
from .data import (
    build_persistence_day_ahead_forecast,
    load_observed_weather,
    load_peak_load,
    observed_weather_for_eda,
)
from .features import build_model_table, flatten_weather_13h, select_model_features
from .models import MODEL_ORDER, TrainingResult, save_training_result, train_and_evaluate


def _write_json(data: dict[str, object], path: Path) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_dataset(config: PipelineConfig) -> tuple[pd.DataFrame, list[str]]:
    config.resolve()
    config.ensure_output_dirs()
    if not config.load_path.exists():
        raise FileNotFoundError(f"Load file not found: {config.load_path}")
    if not config.weather_path.exists():
        raise FileNotFoundError(f"Weather file not found: {config.weather_path}")

    peak_load = load_peak_load(config.load_path)
    observed = load_observed_weather(config.weather_path)
    observed_eda = observed_weather_for_eda(observed, config.target_hours)
    forecast = build_persistence_day_ahead_forecast(
        observed,
        target_hours=config.target_hours,
        issue_hour_local=config.issue_hour_local,
    )
    weather_features = flatten_weather_13h(forecast, config.target_hours)
    model_table = build_model_table(
        peak_load,
        weather_features,
        load_lag_start=config.load_lag_start,
        load_lag_count=config.load_lag_count,
    )
    feature_names = select_model_features(model_table, config.max_features)

    observed_eda.to_csv(config.artifacts_dir / "observed_weather_10_22.csv", index=False)
    forecast.to_csv(
        config.artifacts_dir / "persistence_weather_forecast_audit.csv", index=False
    )
    weather_features.to_csv(config.artifacts_dir / "weather_features_13h.csv", index=False)
    model_table.to_csv(config.artifacts_dir / "model_dataset.csv", index=False)
    (config.artifacts_dir / "selected_features.txt").write_text(
        "\n".join(feature_names) + "\n", encoding="utf-8"
    )
    return model_table, feature_names


def forecasting_protocol(config: PipelineConfig, feature_count: int) -> dict[str, object]:
    first_lead = min(config.target_hours) + 24 - config.issue_hour_local
    last_lead = max(config.target_hours) + 24 - config.issue_hour_local
    return {
        "task": "day-ahead peak-load forecasting",
        "forecast_issue_time": f"D-1 {config.issue_hour_local:02d}:00 local time",
        "target_day": "D",
        "target_peak_window": "D 10:00-22:00",
        "prediction_horizon_hours": [first_lead, last_lead],
        "weather_predictor": (
            "persistence proxy: observations from D-1 at the same 10:00-22:00 hours"
        ),
        "weather_availability_check": "source_valid_time <= issue_time for every row",
        "load_history": (
            f"lags t-{config.load_lag_start} through "
            f"t-{config.load_lag_start + config.load_lag_count - 1}; "
            "the D-1 peak window ends at 22:00 and is available at the 23:00 issue time"
        ),
        "weather_window_hours": list(config.target_hours),
        "weather_window_size": len(config.target_hours),
        "formula_denominators": {
            "mean": 13,
            "sample_standard_deviation": 12,
            "mean_consecutive_difference": 12,
        },
        "feature_count": feature_count,
        "feature_limit_for_tabpfn": config.max_features,
        "target_scaling": "fit on training set only",
        "evaluation": "inverse-transform predictions before computing all metrics",
        "metric_units": {
            "R2": "dimensionless",
            "MSE": "MW^2",
            "RMSE": "MW",
            "MAE": "MW",
            "MAPE": "%",
        },
        "split": "chronological 80% train / 20% test",
        "configuration": config.as_serializable_dict(),
    }


def run_training(
    config: PipelineConfig,
    model_names: Iterable[str] = MODEL_ORDER,
) -> TrainingResult:
    model_table, feature_names = prepare_dataset(config)
    result = train_and_evaluate(model_table, feature_names, config, model_names)
    save_training_result(result, config.artifacts_dir)
    protocol = forecasting_protocol(config, len(feature_names))
    _write_json(protocol, config.artifacts_dir / "forecasting_protocol.json")
    print(result.metrics.to_string(index=False))
    return result
