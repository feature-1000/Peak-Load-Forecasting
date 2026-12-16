from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .config import PipelineConfig
from .data import WEATHER_VARS, load_peak_load


MODEL_COLORS = {
    "DecisionTree": "#4E79A7",
    "RandomForest": "#59A14F",
    "XGBoost": "#F28E2B",
    "LightGBM": "#76B7B2",
    "AdaBoost": "#EDC948",
    "GradientBoosting": "#B07AA1",
    "CatBoost": "#FF9DA7",
    "TabPFN": "#E15759",
}
THEME = {
    "true": "#2F4B7C",
    "predicted": "#E15759",
    "ci": "#76B7B2",
    "grid": "#D0D0D0",
    "label": "#333333",
}


def configure_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
        }
    )


def _save(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _describe(values: pd.Series) -> dict[str, float]:
    data = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    return {
        "Count": len(data),
        "Mean": float(np.mean(data)),
        "Median": float(np.median(data)),
        "Min": float(np.min(data)),
        "Max": float(np.max(data)),
        "Std": float(np.std(data, ddof=1)),
        "Skewness": float(stats.skew(data)),
        "Kurtosis": float(stats.kurtosis(data)),
    }


def write_tables(
    load: pd.DataFrame,
    weather: pd.DataFrame,
    metrics: pd.DataFrame,
    table_dir: Path,
) -> None:
    rows = [{"Dataset": "Power Load", "Variable": "peak_load", **_describe(load["peak_load"])}]
    for county, county_frame in weather.groupby("county", sort=True):
        for variable in WEATHER_VARS:
            rows.append(
                {
                    "Dataset": f"Weather-{str(county).replace('_', ' ')}",
                    "Variable": variable,
                    **_describe(county_frame[variable]),
                }
            )
    table1 = pd.DataFrame(rows)
    numeric = ["Mean", "Median", "Min", "Max", "Std", "Skewness", "Kurtosis"]
    table1[numeric] = table1[numeric].round(3)
    table1.to_csv(table_dir / "Table1_descriptive_statistics.csv", index=False)
    table1.to_excel(table_dir / "Table1_descriptive_statistics.xlsx", index=False)

    table4 = metrics[
        ["Model", "R2", "MSE_MW2", "RMSE_MW", "MAE_MW", "MAPE_pct"]
    ].copy()
    table4.columns = ["Model", "R²", "MSE (MW²)", "RMSE (MW)", "MAE (MW)", "MAPE (%)"]
    table4 = table4.sort_values("R²", ascending=False).reset_index(drop=True)
    table4.to_csv(table_dir / "Table4_model_performance_original_scale.csv", index=False)
    table4.to_excel(table_dir / "Table4_model_performance_original_scale.xlsx", index=False)


def plot_load_figures(load: pd.DataFrame, figure_dir: Path) -> None:
    load = load.copy()
    load["month"] = load["date"].dt.month
    load["quarter"] = load["date"].dt.quarter

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(load["date"], load["peak_load"], linewidth=1.2, color="#2E86AB", alpha=0.8)
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Peak Load (MW)", fontsize=10)
    ax.grid(True, alpha=0.3)
    for year in sorted(load["date"].dt.year.unique())[1:]:
        year_start = pd.Timestamp(f"{year}-01-01")
        if load["date"].min() <= year_start <= load["date"].max():
            ax.axvline(year_start, color="red", linestyle="--", alpha=0.5, linewidth=1)
            ax.text(year_start, ax.get_ylim()[1] * 0.9, str(year), rotation=90, color="red")
    values = {
        "Mean": load["peak_load"].mean(),
        "Median": load["peak_load"].median(),
        "Max": load["peak_load"].max(),
        "Min": load["peak_load"].min(),
        "Std Dev": load["peak_load"].std(),
    }
    ax.axhline(values["Mean"], color="orange", linestyle=":", alpha=0.7, linewidth=2)
    ax.text(
        0.02,
        0.95,
        "\n".join(f"{key}: {value:.1f} MW" for key, value in values.items()),
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
        fontsize=11,
        va="top",
    )
    _save(fig, figure_dir / "fig1_peak_load_timeseries.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=load, x="month", y="peak_load", palette="Blues", ax=axes[0])
    axes[0].set(xlabel="Month", ylabel="Peak Load (MW)")
    sns.boxplot(data=load, x="quarter", y="peak_load", palette="Greens", ax=axes[1])
    axes[1].set(xlabel="Quarter", ylabel="Peak Load (MW)")
    _save(fig, figure_dir / "fig4_load_boxplots.png")

    try:
        import calmap

        series = load.set_index("date")["peak_load"]
        fig, _ = calmap.calendarplot(
            series,
            cmap="YlGnBu",
            fillcolor="lightgrey",
            linewidth=0.5,
            fig_kws={"figsize": (16, 6)},
        )
        fig.savefig(figure_dir / "fig3_calendar_heatmap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("calmap is not installed; skipping the optional calendar heatmap.")


def plot_weather_figures(weather: pd.DataFrame, figure_dir: Path) -> None:
    data = weather.copy()
    data["county_label"] = data["county"].str.replace("_", " ", regex=False)
    data["month"] = pd.to_datetime(data["target_date"]).dt.month

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    sns.histplot(data["dew_point_temp"], bins=50, kde=True, color="steelblue", ax=axes[0])
    axes[0].set(xlabel="Dew Point Temp (°C)", ylabel="Count")
    sns.kdeplot(
        data=data,
        x="relative_humidity",
        hue="county_label",
        fill=True,
        common_norm=False,
        alpha=0.4,
        ax=axes[1],
    )
    axes[1].set(xlabel="Relative Humidity (%)", ylabel="Density")
    sns.kdeplot(
        data=data,
        x="wind_speed_2min",
        hue="county_label",
        fill=True,
        alpha=0.3,
        ax=axes[2],
    )
    axes[2].set(xlabel="2-Min Wind Speed (m/s)", ylabel="Density")
    _save(fig, figure_dir / "weather_combined_distributions.png", dpi=400)

    humidity = data.groupby(["hour", "county_label"])["relative_humidity"].mean().unstack()
    temperature = data.groupby(["hour", "county_label"])["temperature"].mean().unstack()
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    for index, county in enumerate(humidity.columns):
        color = palette[index % len(palette)]
        ax1.plot(
            humidity.index,
            humidity[county],
            color=color,
            linewidth=2.5,
            alpha=0.8,
            marker="o",
            markersize=5,
            label=f"{county} RH",
        )
        ax2.plot(
            temperature.index,
            temperature[county],
            color=color,
            linestyle="--",
            linewidth=2,
            marker="s",
            markersize=5,
            label=f"{county} Temp",
        )
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=4,
        fontsize=9,
    )
    ax1.set(xlabel="Hour of Day", ylabel="Relative Humidity (%)")
    ax2.set_ylabel("Temperature (°C)")
    ax1.grid(alpha=0.3)
    fig.subplots_adjust(top=0.85)
    _save(fig, figure_dir / "county_4_humidity_temp_diurnal.png")

    corr = data[list(WEATHER_VARS)].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr, cmap="YlGnBu", vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="white", fontsize=6, weight="bold")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(image, ax=ax, shrink=0.8).set_label("Spearman Correlation", rotation=270, labelpad=15)
    _save(fig, figure_dir / "weather_4_correlation_heatmap.png")

    sample = data.sample(min(5000, len(data)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 4))
    scatter = ax.scatter(
        sample["temperature"],
        sample["relative_humidity"],
        c=sample["precipitation_1h"],
        cmap="coolwarm",
        alpha=0.6,
        s=18,
        edgecolors="none",
    )
    ax.set(xlabel="Temperature (°C)", ylabel="Relative Humidity (%)")
    fig.colorbar(scatter, ax=ax).set_label("Hourly Precipitation (mm)")
    _save(fig, figure_dir / "weather_1_temp_rh_scatter.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    sns.boxplot(data=data, x="month", y="temperature", palette="coolwarm", ax=axes[0])
    axes[0].set(xlabel="Month", ylabel="Temperature (°C)")
    sns.boxplot(data=data, x="month", y="relative_humidity", palette="Blues", ax=axes[1])
    axes[1].set(xlabel="Month", ylabel="Relative Humidity (%)")
    sns.boxplot(data=data, x="month", y="wind_speed_2min", palette="Greens", ax=axes[2])
    axes[2].set(xlabel="Month", ylabel="Wind Speed (m/s)")
    _save(fig, figure_dir / "monthly_weather_boxplots.png", dpi=400)


def plot_model_figures(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    artifacts_dir: Path,
    figure_dir: Path,
) -> None:
    lookup = metrics.set_index("Model")
    model_order = [name for name in lookup.index if f"pred_{name}_MW" in predictions]
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    for ax, model in zip(axes.ravel(), model_order):
        actual = predictions["actual_MW"].to_numpy()
        predicted = predictions[f"pred_{model}_MW"].to_numpy()
        low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        ax.scatter(actual, predicted, alpha=0.6, s=40, color=MODEL_COLORS[model], edgecolors="white", linewidth=0.5)
        ax.plot([low, high], [low, high], "r--", linewidth=1, alpha=0.8)
        ax.text(0.05, 0.95, f"R² = {lookup.loc[model, 'R2']:.4f}", transform=ax.transAxes, va="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        ax.set(title=model, xlabel="Actual Peak Load (MW)", ylabel="Predicted Peak Load (MW)", xlim=(low, high), ylim=(low, high))
        ax.set_aspect("equal")
    for ax in axes.ravel()[len(model_order):]:
        ax.axis("off")
    _save(fig, figure_dir / "model_comparison_scatter.png")

    top4 = metrics.nlargest(min(4, len(metrics)), "R2")["Model"].tolist()
    styles = {
        "TabPFN": dict(color="#E15759", linestyle="-", marker="X", markersize=5, linewidth=2),
        "RandomForest": dict(color="#59A14F", linestyle="--", marker="s", markersize=4, linewidth=1.5),
        "LightGBM": dict(color="#76B7B2", linestyle="-.", marker="D", markersize=4, linewidth=1.5),
        "GradientBoosting": dict(color="#B07AA1", linestyle=":", marker="*", markersize=5, linewidth=1.5),
    }
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.plot(predictions["date"], predictions["actual_MW"], label="True Values", color=THEME["true"], linewidth=2.5, zorder=10)
    for model in top4:
        style = styles.get(model, dict(color=MODEL_COLORS[model], linestyle="--", linewidth=1.5))
        ax.plot(predictions["date"], predictions[f"pred_{model}_MW"], label=f"{model} (R²={lookup.loc[model, 'R2']:.3f})", alpha=0.85, **style)
    ax.set(xlabel="Date", ylabel="Peak Load (MW)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, fontsize=10)
    ax.grid(True, color=THEME["grid"], linestyle=":", alpha=0.7)
    fig.autofmt_xdate()
    _save(fig, figure_dir / "fig4_top4_models_comparison.png")

    zoom = predictions.loc[predictions["date"].between("2023-10-01", "2023-11-01")]
    if zoom.empty:
        zoom = predictions.tail(32)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(zoom["date"], zoom["actual_MW"], color=THEME["true"], linewidth=2.5)
    for model in top4:
        style = styles.get(model, dict(color=MODEL_COLORS[model], linestyle="--", linewidth=1.5))
        ax.plot(zoom["date"], zoom[f"pred_{model}_MW"], alpha=0.85, **style)
    ax.set_ylabel("Peak Load (MW)")
    ax.grid(True, color=THEME["grid"], linestyle=":", alpha=0.7)
    fig.autofmt_xdate()
    _save(fig, figure_dir / "fig5_sep_oct_prediction.png")

    interval_path = artifacts_dir / "tabpfn_intervals_original_scale.csv"
    if interval_path.exists():
        interval = pd.read_csv(interval_path, parse_dates=["date"])
        outside = ~interval["covered_80"].astype(bool)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(interval["date"], interval["actual_MW"], label="True Values", marker="o", color=THEME["true"], markersize=4)
        ax.plot(interval["date"], interval["predicted_MW"], label="Predicted Values", marker="x", linestyle="--", color=THEME["predicted"], markersize=4)
        ax.fill_between(interval["date"], interval["q10_MW"], interval["q90_MW"], color=THEME["ci"], alpha=0.2, label="80% Prediction Interval")
        ax.scatter(interval.loc[outside, "date"], interval.loc[outside, "actual_MW"], color="red", s=60, marker="D", facecolors="none", label="True Values Outside PI")
        ax.set(xlabel="Date", ylabel="Peak Load (MW)")
        ax.legend(fontsize=10)
        _save(fig, figure_dir / "fig2_peak_load_test_period.png")

    radar = metrics.set_index("Model")[["R2", "MSE_MW2", "RMSE_MW", "MAE_MW", "MAPE_pct"]]
    scores = pd.DataFrame(index=radar.index)
    scores["R2"] = (radar["R2"] - radar["R2"].min()) / (radar["R2"].max() - radar["R2"].min())
    for column in ["MSE_MW2", "RMSE_MW", "MAE_MW", "MAPE_pct"]:
        scores[column] = (radar[column].max() - radar[column]) / (radar[column].max() - radar[column].min())
    labels = ["R²", "MSE", "RMSE", "MAE", "MAPE"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist() + [0]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    for model in metrics.sort_values("R2", ascending=False)["Model"]:
        values = scores.loc[model].tolist() + [scores.loc[model].iloc[0]]
        ax.plot(angles, values, "o-", linewidth=1.8, label=model, color=MODEL_COLORS[model], alpha=0.8)
        ax.fill(angles, values, alpha=0.08, color=MODEL_COLORS[model])
    ax.set_xticks(angles[:-1], labels)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10), fontsize=8)
    _save(fig, figure_dir / "fig_radar_models.png")

    ordered = metrics.sort_values("R2")
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.barh(ordered["Model"], ordered["R2"], color=plt.cm.viridis(np.linspace(0.3, 0.9, len(ordered))), alpha=0.8)
    for bar, value in zip(bars, ordered["R2"]):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontweight="bold", fontsize=9)
    ax.set_xlabel("R² Score")
    ax.set_xlim(min(0, ordered["R2"].min() - 0.05), 1)
    _save(fig, figure_dir / "fig_r2_comparison.png")

    ordered = metrics.sort_values("Model").reset_index(drop=True)
    x = np.arange(len(ordered))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].bar(x - width / 2, ordered["RMSE_MW"], width, label="RMSE (MW)", color="#DEB887", alpha=0.8)
    axes[0].bar(x + width / 2, ordered["MAE_MW"], width, label="MAE (MW)", color="#B19CD9", alpha=0.8)
    axes[0].set_xticks(x, ordered["Model"], rotation=45, ha="right")
    axes[0].set_ylabel("Error (MW)")
    axes[0].legend(ncol=2, loc="upper center")
    axes[1].barh(ordered["Model"], ordered["MSE_MW2"], color="#8B9DC3", alpha=0.8)
    axes[1].set_xlabel("MSE (MW²)")
    _save(fig, figure_dir / "fig_error_metrics_with_horizontal_legend.png")


def plot_shap_aggregates(artifacts_dir: Path, figure_dir: Path) -> None:
    values_path = artifacts_dir / "shap_values_mw.npy"
    names_path = artifacts_dir / "shap_feature_names.npy"
    if not values_path.exists() or not names_path.exists():
        print("SHAP artifacts not found; skipping SHAP aggregate plots.")
        return
    values = np.load(values_path)
    names = np.load(names_path, allow_pickle=True).astype(str)
    mean_abs = np.mean(np.abs(values), axis=0)

    groups = {
        "location_shap_influence.png": ["Shangli", "Urban_districts", "Luxi", "Lianhua"],
        "hour_shap_influence.png": [f"h{hour:02d}" for hour in range(10, 23)],
        "met_var_shap_influence.png": list(WEATHER_VARS),
    }
    for filename, labels in groups.items():
        totals = [sum(mean_abs[i] for i, name in enumerate(names) if label.lower() in name.lower()) for label in labels]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar([label.replace("_", " ") for label in labels], totals, color=sns.color_palette("husl", len(labels)), alpha=0.7)
        ax.set_ylabel("Aggregated mean |SHAP| (MW)")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        _save(fig, figure_dir / filename)


def run_plotting(config: PipelineConfig) -> None:
    config.resolve()
    config.ensure_output_dirs()
    configure_style()
    load = load_peak_load(config.load_path)
    weather = pd.read_csv(
        config.artifacts_dir / "observed_weather_10_22.csv",
        parse_dates=["valid_time", "target_date"],
    )
    metrics = pd.read_csv(config.artifacts_dir / "model_metrics_mw.csv")
    predictions = pd.read_csv(
        config.artifacts_dir / "model_predictions_mw.csv", parse_dates=["date"]
    )
    write_tables(load, weather, metrics, config.tables_dir)
    plot_load_figures(load, config.figures_dir)
    plot_weather_figures(weather, config.figures_dir)
    plot_model_figures(metrics, predictions, config.artifacts_dir, config.figures_dir)
    plot_shap_aggregates(config.artifacts_dir, config.figures_dir)
    print(f"Tables: {config.tables_dir}")
    print(f"Figures: {config.figures_dir}")
