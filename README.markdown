# Day-Ahead Peak-Load Forecasting

This repository is the structured, reproducible implementation accompanying the
revised peak-load forecasting study. It converts the original experiment and
plotting notebooks into a Python package while retaining the figure style and the
eight-model comparison.

## Data privacy

The real `dataset.csv` load series and `气象资料（国家站）.xlsx` meteorological
workbook are confidential and are **not included**. The repository contains only
a fully synthetic, schema-compatible data generator. Generated data and all files
placed under `data/` are excluded by `.gitignore`.

```bash
python data/generate_synthetic_data.py
```

The generator creates local demonstration inputs with the same filenames expected
by the default configuration. The generated values are independent simulations;
they are not derived from the paper data and must not be interpreted as the paper's
reported results.

## Operational forecasting protocol

- Forecast issue time: **23:00 on target day D-1**.
- Forecast target: peak load during **10:00–22:00 on day D**.
- Weather input: a reproducible persistence proxy that uses observations from
  D-1 at the same hours. The pipeline verifies that every source timestamp is no
  later than the issue time.
- Load history: lagged peak loads beginning at `t-1`. The previous day's peak
  window has ended at 22:00, so it is available at the 23:00 issue time.
- Split: chronological 80% training and 20% testing. Imputation and scaling are
  fitted on the training period only.
- Evaluation: predictions are inverse-transformed before all metrics are computed.
  MSE is reported in MW², RMSE and MAE in MW, and MAPE in percent.
- The selected meteorological window contains 13 hourly observations. The mean,
  sample standard deviation, and mean consecutive difference use denominators
  13, 12, and 12, respectively.

The audit-ready timestamps, lead times, settings, formula definitions, and units
are saved to `artifacts/forecasting_protocol.json` after training.

## Project structure

```text
Peak-Load-Forecasting/
├── data/
│   ├── README.md
│   └── generate_synthetic_data.py
├── src/
│   ├── peak_load_forecasting/
│   │   ├── data.py              # private-schema input and weather proxy
│   │   ├── features.py          # 13-hour and lag/calendar features
│   │   ├── models.py            # eight models and MW-scale evaluation
│   │   ├── shap_analysis.py     # optional permutation SHAP, no extensions
│   │   ├── plotting.py          # paper figures and Tables 1/4
│   │   ├── pipeline.py          # end-to-end orchestration and protocol audit
│   │   └── cli.py               # command-line interface
│   └── *.py                     # compatibility entry points for the old layout
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional SHAP and calendar heatmap dependencies:

```bash
python -m pip install -e ".[explain,calendar]"
```

## Reproduce the demonstration workflow

Generate synthetic inputs, train once, and create all tables and figures:

```bash
python data/generate_synthetic_data.py
peak-load-forecast all
```

The eight default regressors are Decision Tree, Random Forest, XGBoost, LightGBM,
AdaBoost, Gradient Boosting, CatBoost, and TabPFN. TabPFN defaults to CPU to avoid
CUDA binary/architecture mismatches. On a compatible environment it can be changed:

```bash
peak-load-forecast train --tabpfn-device cuda
```

The steps may also be run separately:

```bash
peak-load-forecast prepare
peak-load-forecast train
peak-load-forecast plot
peak-load-forecast shap --sample-size 10
```

To use private inputs without placing them in the repository, pass absolute paths:

```bash
peak-load-forecast all \
  --load-path /private/location/dataset.csv \
  --weather-path /private/location/气象资料（国家站）.xlsx
```

## Outputs

- `artifacts/model_metrics_mw.csv`: Table 4 source values on the original scale.
- `artifacts/model_predictions_mw.csv`: actual and predicted test values in MW.
- `artifacts/persistence_weather_forecast_audit.csv`: source, issue, valid, and lead timestamps.
- `Tables/`: formatted Table 1 and Table 4 CSV/XLSX files.
- `Figure/`: load, weather, model-comparison, interval, and optional SHAP figures.

These output directories are ignored by Git so private results cannot be committed
accidentally.

## Legacy-compatible commands

The original top-level script names remain available. For example:

```bash
python src/model_training.py
python src/visualization.py
python src/shap_analysis.py
```

They delegate to the same package pipeline and do not contain duplicated logic.
