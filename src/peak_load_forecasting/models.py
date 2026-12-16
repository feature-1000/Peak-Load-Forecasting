from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import PipelineConfig
from .evaluation import regression_metrics_mw
from .features import chronological_split_index


MODEL_ORDER = (
    "DecisionTree",
    "RandomForest",
    "XGBoost",
    "LightGBM",
    "AdaBoost",
    "GradientBoosting",
    "CatBoost",
    "TabPFN",
)


@dataclass
class TrainingResult:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    fitted_models: dict[str, object]
    prepared: dict[str, object]


def build_models(config: PipelineConfig, names: Iterable[str] = MODEL_ORDER) -> dict[str, object]:
    requested = set(names)
    unknown = requested.difference(MODEL_ORDER)
    if unknown:
        raise ValueError(f"Unknown model names: {sorted(unknown)}")

    models: dict[str, object] = {}
    if "DecisionTree" in requested:
        models["DecisionTree"] = DecisionTreeRegressor(random_state=config.random_state)
    if "RandomForest" in requested:
        models["RandomForest"] = RandomForestRegressor(
            n_estimators=config.n_estimators,
            random_state=config.random_state,
            n_jobs=-1,
        )
    if "XGBoost" in requested:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=config.n_estimators,
            random_state=config.random_state,
            objective="reg:squarederror",
            n_jobs=-1,
        )
    if "LightGBM" in requested:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = LGBMRegressor(
            n_estimators=config.n_estimators,
            random_state=config.random_state,
            verbosity=-1,
            n_jobs=-1,
        )
    if "AdaBoost" in requested:
        models["AdaBoost"] = AdaBoostRegressor(
            n_estimators=config.n_estimators,
            random_state=config.random_state,
        )
    if "GradientBoosting" in requested:
        models["GradientBoosting"] = GradientBoostingRegressor(
            n_estimators=config.n_estimators,
            random_state=config.random_state,
        )
    if "CatBoost" in requested:
        from catboost import CatBoostRegressor

        models["CatBoost"] = CatBoostRegressor(
            iterations=config.n_estimators,
            random_seed=config.random_state,
            verbose=False,
            allow_writing_files=False,
        )
    if "TabPFN" in requested:
        from tabpfn import TabPFNRegressor

        models["TabPFN"] = TabPFNRegressor(
            device=config.tabpfn_device,
            random_state=config.random_state,
            n_estimators=config.n_estimators,
            memory_saving_mode="auto",
            ignore_pretraining_limits=False,
        )
    return {name: models[name] for name in MODEL_ORDER if name in models}


def prepare_training_arrays(
    frame: pd.DataFrame,
    feature_names: list[str],
    config: PipelineConfig,
) -> dict[str, object]:
    split = chronological_split_index(len(frame), config.test_ratio)
    train = frame.iloc[:split]
    test = frame.iloc[split:]
    imputer = SimpleImputer(strategy="median")
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_train_imputed = imputer.fit_transform(train[feature_names])
    x_test_imputed = imputer.transform(test[feature_names])
    x_train = x_scaler.fit_transform(x_train_imputed)
    x_test = x_scaler.transform(x_test_imputed)
    y_train_mw = train["peak_load"].to_numpy(dtype=float)
    y_test_mw = test["peak_load"].to_numpy(dtype=float)
    y_train = y_scaler.fit_transform(y_train_mw.reshape(-1, 1)).ravel()

    return {
        "feature_names": feature_names,
        "train_dates": train["date"].reset_index(drop=True),
        "test_dates": test["date"].reset_index(drop=True),
        "X_train_scaled": x_train,
        "X_test_scaled": x_test,
        "y_train_scaled": y_train,
        "y_train_mw": y_train_mw,
        "y_test_mw": y_test_mw,
        "imputer": imputer,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "split_index": split,
    }


def _inverse_target(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()


def _tabpfn_quantiles_mw(
    model: object,
    x_test: np.ndarray,
    scaler: StandardScaler,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(
        model.predict(x_test, output_type="quantiles", quantiles=[0.10, 0.90]),
        dtype=float,
    )
    if values.shape == (2, len(x_test)):
        values = values.T
    if values.shape != (len(x_test), 2):
        raise ValueError(f"Unexpected TabPFN quantile shape: {values.shape}")
    return _inverse_target(values[:, 0], scaler), _inverse_target(values[:, 1], scaler)


def train_and_evaluate(
    frame: pd.DataFrame,
    feature_names: list[str],
    config: PipelineConfig,
    model_names: Iterable[str] = MODEL_ORDER,
) -> TrainingResult:
    model_names = tuple(model_names)
    if len(feature_names) > config.max_features and "TabPFN" in set(model_names):
        raise ValueError(
            f"TabPFN received {len(feature_names)} features; maximum is {config.max_features}."
        )
    prepared = prepare_training_arrays(frame, feature_names, config)
    x_train = prepared["X_train_scaled"]
    x_test = prepared["X_test_scaled"]
    y_train = prepared["y_train_scaled"]
    y_test_mw = prepared["y_test_mw"]
    y_scaler = prepared["y_scaler"]

    predictions = pd.DataFrame(
        {
            "date": prepared["test_dates"],
            "actual_MW": y_test_mw,
        }
    )
    metric_rows: list[dict[str, float | str]] = []
    fitted: dict[str, object] = {}
    for name, model in build_models(config, model_names).items():
        print(f"Training {name} ...", flush=True)
        started = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        predicted_scaled = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
        predicted_mw = _inverse_target(predicted_scaled, y_scaler)
        predictions[f"pred_{name}_MW"] = predicted_mw
        row: dict[str, float | str] = {"Model": name}
        row.update(regression_metrics_mw(y_test_mw, predicted_mw))
        row["Fit_seconds"] = fit_seconds
        metric_rows.append(row)
        fitted[name] = model

        if name == "TabPFN":
            lower, upper = _tabpfn_quantiles_mw(model, x_test, y_scaler)
            predictions["TabPFN_q10_MW"] = lower
            predictions["TabPFN_q90_MW"] = upper

    metrics = pd.DataFrame(metric_rows).set_index("Model").reindex(
        [name for name in MODEL_ORDER if name in fitted]
    ).reset_index()
    return TrainingResult(metrics, predictions, fitted, prepared)


def save_training_result(result: TrainingResult, artifacts_dir: str | Path) -> None:
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(artifacts_dir / "model_metrics_mw.csv", index=False)
    result.metrics.to_excel(artifacts_dir / "model_metrics_mw.xlsx", index=False)
    result.predictions.to_csv(artifacts_dir / "model_predictions_mw.csv", index=False)
    interval_columns = [
        "date",
        "actual_MW",
        "pred_TabPFN_MW",
        "TabPFN_q10_MW",
        "TabPFN_q90_MW",
    ]
    if set(interval_columns).issubset(result.predictions.columns):
        interval = result.predictions[interval_columns].copy()
        interval = interval.rename(
            columns={
                "pred_TabPFN_MW": "predicted_MW",
                "TabPFN_q10_MW": "q10_MW",
                "TabPFN_q90_MW": "q90_MW",
            }
        )
        interval["covered_80"] = interval["actual_MW"].between(
            interval["q10_MW"], interval["q90_MW"]
        )
        interval.to_csv(
            artifacts_dir / "tabpfn_intervals_original_scale.csv", index=False
        )
    joblib.dump(result.prepared, artifacts_dir / "prepared_training_data.joblib")
    serializable_models = {
        name: model for name, model in result.fitted_models.items() if name != "TabPFN"
    }
    joblib.dump(serializable_models, artifacts_dir / "fitted_sklearn_models.joblib")
